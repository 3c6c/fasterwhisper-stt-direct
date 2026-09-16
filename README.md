# Whisper Live Stream STT

Headless, continuous real-time speech-to-text dictation powered by `faster-whisper`. It streams words directly into your active window as you speak (like ChatGPT voice mode) and saves each recording under `~/Music/whisper-recordings/` with an incremental ID.

---

## Files

- **`whisper_stream.py`**: The core continuous dictation engine. Captures microphone audio, performs streaming transcription, pastes words smoothly into the focused window, and saves audio recordings.
- **`whisper-stream-toggle.sh`**: A shell wrapper designed for window manager hotkeys (e.g., XMonad, i3, sxhkd). Pressing the hotkey once starts dictation; pressing it again gracefully stops it and saves the audio.

---

## Requirements

### System Packages (Arch Linux)
```bash
sudo pacman -S xdotool xclip
```
*(On Wayland, install `wl-clipboard` instead).*

### Python Environment

##### Create a virtual environment first
```bash
python -m venv venv
source venv/bin/activate
```
Ensure packages from `requirements.txt` are installed in your virtual environment:
```bash
pip install -r requirements.txt
```

---

## How It Works

1. **Word-by-Word Streaming ("Pasted as you speak")**:
   Audio is processed in short chunks (~1.8s) while speaking. An asynchronous typing worker progressively pastes words onto the screen with natural pacing (50ms interval), avoiding sudden character dumps.
2. **Incremental Audio Persistence**:
   Audio samples are saved directly to `~/Music/whisper-recordings/` (`recording_0001.wav`, `recording_0002.wav`, etc.).
   - Saves automatically after 3 seconds of silence.
   - Saves immediately upon stopping or interrupting the session.
3. **Hallucination & Noise Suppression**:
   Locked to English (`--language en` by default), uses Silero VAD filtering, and disables prompt repetition loops (`condition_on_previous_text=False`).

---

## Usage

### 1. Run in Terminal
```bash
# Direct run (auto-detects local venv and CUDA paths)
./whisper_stream.py
```
- Focus any window (editor, browser, terminal) and speak.
- Press `Ctrl+C` to stop.

### 2. Window Manager Hotkey (Toggle Mode)
Bind `whisper-stream-toggle.sh` to a key combination.

**XMonad (`~/.config/xmonad/xmonad.hs`):**
```haskell
("C-S-n", spawn "$HOME/.local/share/whisper-hotkey/whisper-stream-toggle.sh"),
```

**sxhkd (`~/.config/sxhkd/sxhkdrc`):**
```bash
super + shift + d
    $HOME/.local/share/whisper-hotkey/whisper-stream-toggle.sh
```

- **First press**: Starts listening and typing. Shows notification: *🎤 Whisper Live Typing*.
- **Second press**: Stops listening, finalizes typing, and saves the audio file. Shows notification: *🛑 Whisper Stopped*.

---

## CLI Options

| Option | Default | Description |
|---|---|---|
| `--toggle` | `False` | Toggle execution (starts if idle, stops if active) |
| `--model` | `large-v3` | Faster-Whisper model name |
| `--compute-type` | `int8_float16` | Precision (`int8_float16`, `float16`, `int8`) |
| `--word-delay` | `0.05` | Delay in seconds between streamed words |
| `--max-chunk-sec` | `1.8` | Audio duration before transcribing while talking |
| `--phrase-pause` | `0.45` | Silence duration in seconds to trigger phrase typing |
| `--silence-save-sec`| `3.0` | Silence duration in seconds before saving the WAV file |
| `--recordings-dir` | `~/Music/whisper-recordings` | Directory where audio WAV files are saved |
| `--language` | `en` | Spoken language code |
| `--delay` | `0` | `xdotool` character delay in ms |
