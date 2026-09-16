#!/usr/bin/env python3
"""
Continuous Headless Whisper Dictation
- Runs with no popup or GUI window.
- Continuously types into the active window as you talk (like ChatGPT voice typing).
- Saves recorded audio samples under /home/felix/Music/whisper-recordings/ with incremental IDs.
"""

import os
import sys
import glob

# Ensure script runs with workspace venv and proper NVIDIA library paths
def ensure_environment():
    script_dir = os.path.dirname(os.path.abspath(__file__))
    venv_dir = os.path.join(script_dir, "venv")
    venv_python = os.path.join(venv_dir, "bin/python")

    # 1. Switch to venv python if invoked by system python
    if os.path.isfile(venv_python) and os.path.abspath(sys.prefix) != os.path.abspath(venv_dir):
        if not os.environ.get("_WHISPER_VENV_SWITCHED"):
            os.environ["_WHISPER_VENV_SWITCHED"] = "1"
            try:
                os.execv(venv_python, [venv_python] + sys.argv)
            except Exception as e:
                print(f"[Warning] Could not switch to venv python: {e}", file=sys.stderr)

    # 2. Check cuBLAS / cuDNN paths for LD_LIBRARY_PATH
    cublas = glob.glob(os.path.join(venv_dir, "lib/python*/site-packages/nvidia/cublas/lib"))
    cudnn = glob.glob(os.path.join(venv_dir, "lib/python*/site-packages/nvidia/cudnn/lib"))
    needed = [p for p in cublas + cudnn if os.path.isdir(p)]
    cur_ld = os.environ.get("LD_LIBRARY_PATH", "")

    missing = [p for p in needed if p not in cur_ld.split(":")]
    if missing and not os.environ.get("_WHISPER_LD_SET") and sys.argv and sys.argv[0] != "-":
        new_ld = ":".join(missing + ([cur_ld] if cur_ld else []))
        os.environ["LD_LIBRARY_PATH"] = new_ld
        os.environ["_WHISPER_LD_SET"] = "1"
        try:
            os.execv(sys.executable, [sys.executable] + sys.argv)
        except Exception as e:
            print(f"[Warning] Failed to re-exec with LD_LIBRARY_PATH: {e}", file=sys.stderr)

ensure_environment()

import re
import time
import signal
import queue
import threading
import argparse
import subprocess
import numpy as np
import scipy.io.wavfile as wav


import sounddevice as sd
from faster_whisper import WhisperModel
from faster_whisper.vad import get_speech_timestamps

SAMPLE_RATE = 16000
PID_FILE = "/tmp/whisper_stream.pid"
DEFAULT_RECORDINGS_DIR = os.path.expanduser("~/Music/whisper-recordings")


def notify(title: str, message: str, urgency: str = "normal"):
    """Send desktop notification if notify-send is available."""
    try:
        subprocess.run(
            ["notify-send", title, message, f"--urgency={urgency}"],
            check=False,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
    except Exception:
        pass


def copy_to_clipboard(text: str):
    """Copy text to X11 clipboard via xclip, or wl-copy for Wayland."""
    if not text:
        return
    try:
        subprocess.run(
            ["xclip", "-selection", "clipboard"],
            input=text.encode("utf-8"),
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        return
    except Exception:
        pass
    try:
        subprocess.run(
            ["wl-copy"],
            input=text.encode("utf-8"),
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
    except Exception:
        pass


def type_text(text: str, delay: int = 0):
    """Type text into active focused window using xdotool."""
    if not text:
        return
    try:
        subprocess.run(
            ["xdotool", "type", "--delay", str(delay), text],
            check=False,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
    except Exception as e:
        print(f"[Error typing with xdotool] {e}", file=sys.stderr)


def get_next_recording_path(recordings_dir: str) -> str:
    """Find the next incremental recording ID and return the target file path."""
    os.makedirs(recordings_dir, exist_ok=True)
    existing_files = os.listdir(recordings_dir)
    max_id = 0
    for fname in existing_files:
        m = re.search(r"(?:recording_)?(\d+)\.wav$", fname)
        if m:
            try:
                num = int(m.group(1))
                if num > max_id:
                    max_id = num
            except ValueError:
                pass
    next_id = max_id + 1
    return os.path.join(recordings_dir, f"recording_{next_id:04d}.wav")


# Common Whisper silence hallucinations to filter out
HALLUCINATION_PHRASES = {
    "thank you",
    "thank you.",
    "thank you very much.",
    "thanks for watching",
    "thanks for watching.",
    "gracias",
    "gracias.",
    "subtitles by",
    "bye",
    "bye.",
    "you",
    "you.",
}


class ContinuousWhisperTranscriber:
    def __init__(
        self,
        model_name: str = "large-v3",
        device: str = "cuda",
        compute_type: str = "int8_float16",
        recordings_dir: str = DEFAULT_RECORDINGS_DIR,
        phrase_pause: float = 0.45,
        max_chunk_sec: float = 1.8,
        silence_save_sec: float = 3.0,
        type_delay: int = 0,
        word_delay: float = 0.05,
        language: str = "en",
    ):
        self.recordings_dir = recordings_dir
        self.phrase_pause = phrase_pause
        self.max_chunk_sec = max_chunk_sec
        self.silence_save_sec = silence_save_sec
        self.type_delay = type_delay
        self.word_delay = word_delay
        self.language = language

        print(f"[*] Initializing Faster-Whisper '{model_name}' on {device} ({compute_type})...")
        self.model = self._load_model(model_name, device, compute_type)
        print("[+] Faster-Whisper initialized successfully.")

        self.audio_queue = queue.Queue()
        self.typing_queue = queue.Queue()
        self.running = False
        self._stop_event = threading.Event()

        # Audio sample tracking (immune to system/GPU clock delays)
        self.processed_samples = 0
        self.last_speech_sample = 0
        self.is_speaking = False
        self.has_typed_any = False

        # Audio buffers
        self.rolling_vad_buffer = np.array([], dtype=np.float32)  # Last ~1s for VAD
        self.phrase_audio = []      # Chunks for current phrase being transcribed
        self.session_audio = []     # Chunks for entire recording session
        self.full_transcript = []   # All text typed in current session
        self.emitted_words = []     # Track emitted words for deduplication

        # Start background worker to paste words with natural pacing
        self.typing_thread = threading.Thread(target=self._typing_worker, daemon=True)
        self.typing_thread.start()

    def _typing_worker(self):
        """Background worker that smoothly pastes words onto the screen as you speak."""
        while not self._stop_event.is_set() or not self.typing_queue.empty():
            try:
                token = self.typing_queue.get(timeout=0.05)
            except queue.Empty:
                continue

            type_text(token, delay=self.type_delay)
            self.typing_queue.task_done()
            if self.word_delay > 0:
                time.sleep(self.word_delay)


    def _load_model(self, model_name: str, device: str, compute_type: str):
        """Load Whisper model with intelligent fallbacks."""
        configs = [
            (device, compute_type),
            ("cuda", "int8_float16"),
            ("cuda", "int8"),
            ("cpu", "int8"),
        ]
        seen = set()
        ordered_configs = []
        for d, c in configs:
            if (d, c) not in seen:
                seen.add((d, c))
                ordered_configs.append((d, c))

        for dev, comp in ordered_configs:
            try:
                print(f"    Trying {model_name} on {dev} ({comp})...")
                model = WhisperModel(model_name, device=dev, compute_type=comp)
                return model
            except Exception as e:
                print(f"    [!] Failed to load on {dev} ({comp}): {e}")

        # Final fallback to small on CPU
        print("    [!] Falling back to 'small' on CPU (int8)...")
        return WhisperModel("small", device="cpu", compute_type="int8")

    def _audio_callback(self, indata, frames, time_info, status):
        """Collect raw audio frames from the microphone stream."""
        if status and status.input_overflow:
            print(f"[Warning] Audio input overflow: {status}", file=sys.stderr)
        self.audio_queue.put(indata.flatten().astype(np.float32))

    def _save_session_audio(self):
        """Save accumulated session audio to /home/felix/Music/whisper-recordings/recording_XXXX.wav."""
        if not self.session_audio:
            return

        flat_audio = np.concatenate(self.session_audio, axis=0)
        duration = len(flat_audio) / SAMPLE_RATE

        # Avoid saving tiny accidental pops or empty audio (< 0.5s)
        if duration < 0.5:
            self.session_audio = []
            return

        target_path = get_next_recording_path(self.recordings_dir)
        # Convert float32 [-1.0, 1.0] to int16 for standard WAV format
        audio_int16 = np.clip(flat_audio, -1.0, 1.0)
        audio_int16 = (audio_int16 * 32767).astype(np.int16)

        wav.write(target_path, SAMPLE_RATE, audio_int16)
        print(f"\n[💾 Saved Recording] {target_path} ({duration:.2f}s)")

        # Reset session audio and typing state
        self.session_audio = []
        self.full_transcript = []
        self.emitted_words = []
        self.has_typed_any = False

    def _is_hallucination(self, text: str) -> bool:
        """Check if text is a known Whisper silence/repetition hallucination."""
        cleaned = text.strip().lower()
        if not cleaned:
            return True
        if cleaned in HALLUCINATION_PHRASES:
            return True

        # Extract clean alphanumeric words without punctuation
        words = re.findall(r"\b\w+\b", cleaned)
        if not words:
            return True

        # Hallucination vocabulary commonly repeated during silence/noise
        hallucination_vocab = {
            "thank", "thanks", "you", "very", "much", "for", "watching",
            "gracias", "subtitles", "by", "bye", "amara", "org"
        }
        if all(w in hallucination_vocab for w in words):
            return True

        # Repetitive single word or syllable (e.g. "yeah yeah yeah yeah")
        if len(set(words)) == 1 and len(words) >= 3:
            return True

        return False

    def _transcribe_and_type(self):
        """Transcribe current phrase audio buffer and stream words to typing queue."""
        if not self.phrase_audio:
            return

        audio_chunk = np.concatenate(self.phrase_audio, axis=0)
        duration = len(audio_chunk) / SAMPLE_RATE

        if duration < 0.35:
            return

        try:
            segments, info = self.model.transcribe(
                audio_chunk,
                beam_size=1,  # Greedy for minimal latency in live typing
                language=self.language,
                vad_filter=True,  # Suppress non-speech audio segments
                vad_parameters=dict(min_silence_duration_ms=250, speech_pad_ms=100),
                condition_on_previous_text=False,  # CRITICAL: prevents repetitive hallucination loops
            )

            # Filter valid speech segments
            valid_texts = []
            for seg in segments:
                if seg.no_speech_prob > 0.6:
                    continue
                seg_text = seg.text.strip()
                if self._is_hallucination(seg_text):
                    continue
                valid_texts.append(seg_text)

            text = " ".join(valid_texts).strip()

            if text:
                words = text.split()

                # Deduplicate if continuous boundary repeated the previous word
                if self.emitted_words and words:
                    last_word = self.emitted_words[-1].lower().strip(".,!?\"'")
                    if words[0].lower().strip(".,!?\"'") == last_word:
                        words = words[1:]

                # Stream words into the background typing queue (pasted word-by-word)
                for word in words:
                    if not word:
                        continue
                    token = (" " + word) if self.has_typed_any else word
                    self.has_typed_any = True
                    self.emitted_words.append(word)
                    self.typing_queue.put(token)

                self.full_transcript.append(text)

                # Keep clipboard updated with full session transcript
                combined_transcript = " ".join(self.full_transcript)
                copy_to_clipboard(combined_transcript)

                # Live feedback in terminal
                sys.stdout.write(f"\r[Typing] {combined_transcript}")
                sys.stdout.flush()

        except Exception as e:
            print(f"\n[!] Error during transcription: {e}", file=sys.stderr)
        finally:
            self.phrase_audio = []

    def run(self):
        """Main listening loop."""
        self.running = True
        notify("🎤 Whisper Live Typing", "Listening... Speak into microphone to type.")
        print("\n" + "=" * 60)
        print("  Whisper Live Dictation Active")
        print("  - Speak normally; words stream into active focused window.")
        print(f"  - Audio saves to: {self.recordings_dir}/recording_XXXX.wav")
        print("  - Press Ctrl+C or stop toggle to exit.")
        print("=" * 60 + "\n")

        # 150ms blocks = 2400 samples
        block_size = int(SAMPLE_RATE * 0.15)
        vad_window_samples = int(SAMPLE_RATE * 1.0)  # 1.0s window for reliable VAD check

        with sd.InputStream(
            samplerate=SAMPLE_RATE,
            channels=1,
            dtype="float32",
            blocksize=block_size,
            callback=self._audio_callback,
        ):
            print("[Listening...]")
            while self.running:
                try:
                    chunk = self.audio_queue.get(timeout=0.1)
                except queue.Empty:
                    continue

                self.processed_samples += len(chunk)

                # Maintain rolling window for VAD
                if len(self.rolling_vad_buffer) == 0:
                    self.rolling_vad_buffer = chunk
                else:
                    self.rolling_vad_buffer = np.concatenate(
                        [self.rolling_vad_buffer, chunk]
                    )[-vad_window_samples:]

                # Check VAD on rolling 1.0s window
                speech_timestamps = get_speech_timestamps(self.rolling_vad_buffer)
                window_has_speech = len(speech_timestamps) > 0

                if window_has_speech:
                    if not self.is_speaking:
                        self.is_speaking = True
                    self.last_speech_sample = self.processed_samples
                    self.phrase_audio.append(chunk)
                    self.session_audio.append(chunk)
                else:
                    if self.is_speaking:
                        # Keep brief silence chunk within phrase for natural phoneme ending
                        self.phrase_audio.append(chunk)
                        self.session_audio.append(chunk)

                # Audio time tracking
                if self.is_speaking:
                    silence_sec = (
                        self.processed_samples - self.last_speech_sample
                    ) / SAMPLE_RATE

                    phrase_duration = (
                        sum(len(c) for c in self.phrase_audio) / SAMPLE_RATE
                        if self.phrase_audio
                        else 0.0
                    )

                    # Trigger 1: Continuous speech -> transcribe chunk to keep words flowing live
                    if phrase_duration >= self.max_chunk_sec:
                        self._transcribe_and_type()

                    # Trigger 2: Natural pause in speech -> transcribe phrase immediately
                    elif silence_sec >= self.phrase_pause and phrase_duration >= 0.35:
                        self._transcribe_and_type()

                    # Trigger 3: Extended silence -> Save session audio to recording_XXXX.wav
                    if silence_sec >= self.silence_save_sec:
                        if self.phrase_audio:
                            self._transcribe_and_type()
                        self._save_session_audio()
                        self.is_speaking = False
                        print("\n[Listening...]")

        # Clean shutdown: save any uncommitted speech audio
        if self.phrase_audio:
            self._transcribe_and_type()
        if self.session_audio:
            self._save_session_audio()

        # Wait for any words queued in typing worker to finish being typed
        self.typing_queue.join()
        self._stop_event.set()
        notify("✅ Whisper Stopped", "Voice dictation session finished.")




def handle_toggle():
    """Toggle mechanism: If already running, terminate it; otherwise start and write PID."""
    if os.path.exists(PID_FILE):
        try:
            with open(PID_FILE, "r") as f:
                pid = int(f.read().strip())
            # Check if process is running
            os.kill(pid, 0)
            print(f"[*] Stopping existing Whisper stream process (PID {pid})...")
            os.kill(pid, signal.SIGINT)
            try:
                os.remove(PID_FILE)
            except OSError:
                pass
            notify("🛑 Whisper Stopped", "Voice dictation stopped.")
            sys.exit(0)
        except (ProcessLookupError, ValueError):
            # Stale PID file
            try:
                os.remove(PID_FILE)
            except OSError:
                pass
        except PermissionError:
            print(f"[!] Permission error terminating process {pid}.", file=sys.stderr)
            sys.exit(1)

    # Write current PID
    with open(PID_FILE, "w") as f:
        f.write(str(os.getpid()))


def cleanup_pid():
    if os.path.exists(PID_FILE):
        try:
            with open(PID_FILE, "r") as f:
                if int(f.read().strip()) == os.getpid():
                    os.remove(PID_FILE)
        except Exception:
            pass


def main():
    parser = argparse.ArgumentParser(
        description="Continuous Headless Whisper Voice Dictation"
    )
    parser.add_argument(
        "--toggle",
        action="store_true",
        help="Toggle execution (starts if not running, stops if already running)",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="large-v3",
        help="Whisper model name (default: large-v3)",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda",
        help="Device to run model on (cuda or cpu, default: cuda)",
    )
    parser.add_argument(
        "--compute-type",
        type=str,
        default="int8_float16",
        help="Compute type (default: int8_float16)",
    )
    parser.add_argument(
        "--recordings-dir",
        type=str,
        default=DEFAULT_RECORDINGS_DIR,
        help=f"Directory to save audio recordings (default: {DEFAULT_RECORDINGS_DIR})",
    )
    parser.add_argument(
        "--phrase-pause",
        type=float,
        default=0.45,
        help="Silence duration in seconds to trigger phrase transcription (default: 0.45)",
    )
    parser.add_argument(
        "--max-chunk-sec",
        type=float,
        default=1.8,
        help="Max audio duration in seconds before forcing transcription during continuous speech (default: 1.8)",
    )
    parser.add_argument(
        "--silence-save-sec",
        type=float,
        default=3.0,
        help="Silence duration in seconds before saving the recording file (default: 3.0)",
    )
    parser.add_argument(
        "--delay",
        type=int,
        default=0,
        help="xdotool typing delay in ms (default: 0)",
    )
    parser.add_argument(
        "--word-delay",
        type=float,
        default=0.05,
        help="Delay in seconds between streaming words to simulate pasting pacing (default: 0.05)",
    )
    parser.add_argument(
        "--language",
        type=str,
        default="en",
        help="Spoken language code (default: 'en')",
    )

    args = parser.parse_args()

    if args.toggle:
        handle_toggle()

    app = ContinuousWhisperTranscriber(
        model_name=args.model,
        device=args.device,
        compute_type=args.compute_type,
        recordings_dir=args.recordings_dir,
        phrase_pause=args.phrase_pause,
        max_chunk_sec=args.max_chunk_sec,
        silence_save_sec=args.silence_save_sec,
        type_delay=args.delay,
        word_delay=args.word_delay,
        language=args.language,
    )


    def sig_handler(sig, frame):
        print("\n[*] Stopping Whisper live dictation...")
        app.running = False

    signal.signal(signal.SIGINT, sig_handler)
    signal.signal(signal.SIGTERM, sig_handler)

    try:
        app.run()
    finally:
        cleanup_pid()


if __name__ == "__main__":
    main()
