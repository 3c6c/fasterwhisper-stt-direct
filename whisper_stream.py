#!/usr/bin/env python3
import os
import sys
import glob

def ensure_environment():
    script_dir = os.path.dirname(os.path.abspath(__file__))
    venv_dir = os.path.join(script_dir, "venv")
    venv_python = os.path.join(venv_dir, "bin/python")

    if os.path.isfile(venv_python) and os.path.abspath(sys.prefix) != os.path.abspath(venv_dir):
        if not os.environ.get("_WHISPER_VENV_SWITCHED"):
            os.environ["_WHISPER_VENV_SWITCHED"] = "1"
            try:
                os.execv(venv_python, [venv_python] + sys.argv)
            except Exception as e:
                print(f"[Warning] Could not switch to venv python: {e}", file=sys.stderr)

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
import signal
import queue
import argparse
import collections
import subprocess
import numpy as np
import scipy.io.wavfile as wav
import sounddevice as sd
from faster_whisper import WhisperModel
from faster_whisper.vad import get_vad_model

SAMPLE_RATE = 16000
VAD_FRAME_SIZE = 512
PID_FILE = os.path.join(os.environ.get("XDG_RUNTIME_DIR", "/tmp"), "whisper_stream.pid")
DEFAULT_RECORDINGS_DIR = os.path.expanduser("~/Music/whisper-recordings")

SILENCE_HALLUCINATIONS = {
    "thank you",
    "thank you.",
    "thank you very much",
    "thank you very much.",
    "thanks for watching",
    "thanks for watching.",
    "you",
    "you.",
    ".",
}


def notify(title: str, message: str, urgency: str = "normal"):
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
    if not text:
        return
    for tool, args in [("xclip", ["xclip", "-selection", "clipboard"]), ("wl-copy", ["wl-copy"])]:
        try:
            subprocess.run(
                args,
                input=text.encode("utf-8"),
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            return
        except Exception:
            continue


def type_text(text: str, delay: int = 12):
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
        print(f"Error typing with xdotool: {e}", file=sys.stderr)


def get_next_recording_path(recordings_dir: str) -> str:
    os.makedirs(recordings_dir, exist_ok=True)
    max_id = 0
    for fname in os.listdir(recordings_dir):
        m = re.search(r"(?:recording_)?(\d+)\.wav$", fname)
        if m:
            try:
                num = int(m.group(1))
                if num > max_id:
                    max_id = num
            except ValueError:
                pass
    return os.path.join(recordings_dir, f"recording_{max_id + 1:04d}.wav")


class ContinuousWhisperTranscriber:
    def __init__(
        self,
        model_name: str = "large-v3-turbo",
        device: str = "cuda",
        compute_type: str = "float16",
        recordings_dir: str = DEFAULT_RECORDINGS_DIR,
        phrase_pause: float = 0.6,
        min_phrase_sec: float = 0.4,
        min_speech_ms: float = 200.0,
        max_phrase_sec: float = 10.0,
        silence_save_sec: float = 3.0,
        type_delay: int = 12,
        language: str = "en",
        initial_prompt: str = "Dictation text.",
    ):
        self.recordings_dir = recordings_dir
        self.phrase_pause = phrase_pause
        self.min_phrase_sec = min_phrase_sec
        self.min_speech_ms = min_speech_ms
        self.max_phrase_sec = max_phrase_sec
        self.silence_save_sec = silence_save_sec
        self.type_delay = type_delay
        self.language = language
        self.initial_prompt = initial_prompt

        self.model_args = (model_name, device, compute_type)
        self.model = None  # loaded in run() after the mic opens, so no speech is lost during load
        self.vad_model = get_vad_model()

        self.audio_queue = queue.Queue()
        self.running = False

        self.frame_size = VAD_FRAME_SIZE
        pre_pad_frames = max(1, int(0.3 * SAMPLE_RATE / self.frame_size))
        self.pre_buffer = collections.deque(maxlen=pre_pad_frames)

        self.silence_threshold = max(1, int(self.phrase_pause * SAMPLE_RATE / self.frame_size))
        self.silence_save_threshold = max(1, int(self.silence_save_sec * SAMPLE_RATE / self.frame_size))
        self.max_phrase_frames = int(self.max_phrase_sec * SAMPLE_RATE / self.frame_size)
        self.min_speech_frames = max(1, int((self.min_speech_ms / 1000.0) * SAMPLE_RATE / self.frame_size))

        self.speech_buffer = []
        self.session_audio = []
        self.speech_frame_count = 0
        self.is_speaking = False
        self.silence_count = 0
        self.idle_silence_count = 0
        self.full_transcript = []
        self.has_typed_any = False

    def _load_model(self, model_name: str, device: str, compute_type: str):
        try:
            return WhisperModel(model_name, device=device, compute_type=compute_type)
        except Exception as e:
            print(f"Failed to load on {device} ({compute_type}): {e}")
            if device == "cuda":
                try:
                    return WhisperModel(model_name, device="cuda", compute_type="int8_float16")
                except Exception:
                    pass
            print("Falling back to 'small' on CPU (int8)...")
            return WhisperModel("small", device="cpu", compute_type="int8")

    def _audio_callback(self, indata, frames, time_info, status):
        if status and status.input_overflow:
            print(f"Audio input overflow: {status}", file=sys.stderr)
        self.audio_queue.put(indata.flatten().astype(np.float32))

    def _save_session_audio(self):
        if not self.session_audio:
            return

        flat_audio = np.concatenate(self.session_audio, axis=0)
        duration = len(flat_audio) / SAMPLE_RATE

        if duration < 0.5:
            self.session_audio = []
            return

        target_path = get_next_recording_path(self.recordings_dir)
        audio_int16 = np.clip(flat_audio, -1.0, 1.0)
        audio_int16 = (audio_int16 * 32767).astype(np.int16)

        wav.write(target_path, SAMPLE_RATE, audio_int16)
        print(f"\nSaved: {target_path} ({duration:.2f}s)")

        self.session_audio = []
        self.full_transcript = []
        self.has_typed_any = False

    def _transcribe_and_type(self, audio_data: np.ndarray, voice_sec: float = 0.0):
        duration = len(audio_data) / SAMPLE_RATE
        if duration < self.min_phrase_sec:
            return

        try:
            segments, _ = self.model.transcribe(
                audio_data,
                language=self.language,
                condition_on_previous_text=False,
                vad_filter=True,
                vad_parameters=dict(
                    min_silence_duration_ms=500,
                    speech_pad_ms=300,
                ),
                temperature=0.0,
                beam_size=1,
                initial_prompt=self.initial_prompt,
                without_timestamps=True,
                no_repeat_ngram_size=3,
                repetition_penalty=1.2,
            )

            valid_texts = []
            for seg in segments:
                if seg.no_speech_prob > 0.5:
                    continue
                seg_text = seg.text.strip()
                if not seg_text:
                    continue
                if seg_text.lower() in SILENCE_HALLUCINATIONS and (voice_sec < 0.8 or seg.no_speech_prob > 0.2):
                    continue
                valid_texts.append(seg_text)

            text = " ".join(valid_texts).strip()
            if text:
                text_to_type = (" " + text) if self.has_typed_any else text
                self.has_typed_any = True
                self.full_transcript.append(text)

                type_text(text_to_type, delay=self.type_delay)

                combined = " ".join(self.full_transcript)
                copy_to_clipboard(combined)

                sys.stdout.write(f"\r[Transcribed] {combined}\n")
                sys.stdout.flush()

        except Exception as e:
            print(f"\nTranscription error: {e}", file=sys.stderr)

    def _process_frame(self, frame: np.ndarray):
        prob = float(self.vad_model(frame)[0])
        is_speech = prob > 0.5

        if is_speech:
            if not self.is_speaking:
                self.is_speaking = True
                self.speech_buffer = list(self.pre_buffer)
                self.speech_frame_count = 0
            self.speech_buffer.append((frame, prob))
            self.speech_frame_count += 1
            self.session_audio.append(frame)
            self.silence_count = 0
            self.idle_silence_count = 0

            if len(self.speech_buffer) >= self.max_phrase_frames:
                self._flush_speech()
        else:
            if self.is_speaking:
                self.speech_buffer.append((frame, prob))
                self.session_audio.append(frame)
                self.silence_count += 1

                if self.silence_count >= self.silence_threshold:
                    self._flush_speech()
            else:
                self.pre_buffer.append((frame, prob))
                if self.session_audio:
                    self.idle_silence_count += 1
                    if self.idle_silence_count >= self.silence_save_threshold:
                        self._save_session_audio()
                        self.idle_silence_count = 0
                        print("\n[Listening...]")

    def _flush_speech(self):
        if not self.speech_buffer:
            self.is_speaking = False
            self.silence_count = 0
            self.speech_frame_count = 0
            return

        speech_frames = self.speech_frame_count
        voice_sec = speech_frames * self.frame_size / SAMPLE_RATE
        total_sec = len(self.speech_buffer) * self.frame_size / SAMPLE_RATE
        audio_to_transcribe = np.concatenate([item[0] for item in self.speech_buffer], axis=0)

        self.speech_buffer = []
        self.is_speaking = False
        self.silence_count = 0
        self.speech_frame_count = 0

        if speech_frames < self.min_speech_frames or total_sec < self.min_phrase_sec:
            return

        self._transcribe_and_type(audio_to_transcribe, voice_sec)

    def _process_chunk(self, remainder: np.ndarray, chunk: np.ndarray) -> np.ndarray:
        if len(remainder) > 0:
            chunk = np.concatenate([remainder, chunk])
        num_frames = len(chunk) // self.frame_size
        for i in range(num_frames):
            self._process_frame(chunk[i * self.frame_size : (i + 1) * self.frame_size])
        return chunk[num_frames * self.frame_size :]

    def run(self):
        self.running = True
        print("\n" + "=" * 60)
        print("  Whisper Live Dictation Active")
        print("  - Speak normally; words stream into active focused window.")
        print(f"  - Audio saves to: {self.recordings_dir}/recording_XXXX.wav")
        print("  - Press Ctrl+C or stop toggle to exit.")
        print("=" * 60 + "\n")
        print("[Listening...]")

        remainder = np.array([], dtype=np.float32)

        with sd.InputStream(
            samplerate=SAMPLE_RATE,
            channels=1,
            dtype="float32",
            blocksize=self.frame_size,
            callback=self._audio_callback,
        ):
            notify("🎤 Whisper Live Typing", "Listening... speak now, text appears once the model is loaded.")
            print(f"Loading {self.model_args[0]} on {self.model_args[1]} ({self.model_args[2]})...")
            self.model = self._load_model(*self.model_args)
            while self.running:
                try:
                    chunk = self.audio_queue.get(timeout=0.1)
                except queue.Empty:
                    continue
                remainder = self._process_chunk(remainder, chunk)

        # Stream is closed: transcribe audio still queued (e.g. stop pressed during model load).
        while not self.audio_queue.empty():
            remainder = self._process_chunk(remainder, self.audio_queue.get_nowait())

        if self.speech_buffer:
            self._flush_speech()
        if self.session_audio:
            self._save_session_audio()

        notify("🛑 Whisper Stopped", "Voice dictation session finished.")


def handle_toggle():
    if os.path.exists(PID_FILE):
        try:
            with open(PID_FILE, "r") as f:
                pid = int(f.read().strip())
            with open(f"/proc/{pid}/cmdline", "rb") as f:
                if b"whisper_stream.py" not in f.read():
                    raise ProcessLookupError  # PID reused by another program: stale file
            # PID file is left for the running process to remove on exit, blocking a double start while it flushes.
            os.kill(pid, signal.SIGINT)
            notify("🛑 Whisper Stopped", "Voice dictation stopped.")
            sys.exit(0)
        except (ProcessLookupError, FileNotFoundError, ValueError):
            try:
                os.remove(PID_FILE)
            except OSError:
                pass
        except PermissionError:
            print(f"Permission error terminating process {pid}.", file=sys.stderr)
            sys.exit(1)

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
    parser = argparse.ArgumentParser(description="Continuous Whisper Voice Dictation")
    parser.add_argument("--toggle", action="store_true", help="Toggle start/stop")
    parser.add_argument("--model", type=str, default="large-v3-turbo", help="Model name (default: large-v3-turbo)")
    parser.add_argument("--device", type=str, default="cuda", help="Device (default: cuda)")
    parser.add_argument("--compute-type", type=str, default="float16", help="Compute type (default: float16)")
    parser.add_argument("--recordings-dir", type=str, default=DEFAULT_RECORDINGS_DIR, help="Audio output directory")
    parser.add_argument("--phrase-pause", type=float, default=0.6, help="Silence seconds to trigger transcription (default: 0.6)")
    parser.add_argument("--min-phrase-sec", type=float, default=0.4, help="Min phrase duration (default: 0.4)")
    parser.add_argument("--min-speech-ms", type=float, default=200.0, help="Min speech duration in ms (default: 200.0)")
    parser.add_argument("--max-phrase-sec", type=float, default=10.0, help="Max phrase duration (default: 10.0)")
    parser.add_argument("--silence-save-sec", type=float, default=3.0, help="Silence seconds to save WAV (default: 3.0)")
    parser.add_argument("--delay", type=int, default=12, help="xdotool delay in ms (default: 12)")
    parser.add_argument("--language", type=str, default="en", help="Language code (default: en)")
    parser.add_argument("--initial-prompt", type=str, default="Dictation text.", help="Transcription prompt")

    args = parser.parse_args()

    if args.toggle:
        handle_toggle()

    app = ContinuousWhisperTranscriber(
        model_name=args.model,
        device=args.device,
        compute_type=args.compute_type,
        recordings_dir=args.recordings_dir,
        phrase_pause=args.phrase_pause,
        min_phrase_sec=args.min_phrase_sec,
        min_speech_ms=args.min_speech_ms,
        max_phrase_sec=args.max_phrase_sec,
        silence_save_sec=args.silence_save_sec,
        type_delay=args.delay,
        language=args.language,
        initial_prompt=args.initial_prompt,
    )

    def sig_handler(sig, frame):
        app.running = False

    signal.signal(signal.SIGINT, sig_handler)
    signal.signal(signal.SIGTERM, sig_handler)

    try:
        app.run()
    finally:
        cleanup_pid()


if __name__ == "__main__":
    main()
