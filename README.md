# whisper-stream-dictation

Continuous real-time speech-to-text dictation using `faster-whisper` and Silero VAD. Listens via microphone, streams transcriptions directly into the currently focused window using `xdotool`, and saves sessions to `~/Music/whisper-recordings/`.

## Prerequisites

### Dependencies
On Arch Linux:
```bash
sudo pacman -S xdotool xclip
```
*(On Wayland, use `wl-clipboard`)*

### Python Setup
```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

## Usage

### Run directly
```bash
./whisper_stream.py
```

### Hotkey Toggle
Bind `whisper-stream-toggle.sh` to a key combination in your window manager. Press once to start listening, press again to stop.

**sxhkd (`~/.config/sxhkd/sxhkdrc`):**
```bash
super + shift + d
    $HOME/.local/share/whisper-hotkey/whisper-stream-toggle.sh
```

**XMonad (`~/.config/xmonad/xmonad.hs`):**
```haskell
("C-S-n", spawn "$HOME/.local/share/whisper-hotkey/whisper-stream-toggle.sh"),
```

**i3 (`~/.config/i3/config`):**
```bash
bindsym $mod+Shift+d exec --no-startup-id ~/.local/share/whisper-hotkey/whisper-stream-toggle.sh
```

## Options

| Flag | Default | Description |
|---|---|---|
| `--toggle` | `False` | Toggle start/stop via PID file |
| `--model` | `large-v3-turbo` | Faster-Whisper model name |
| `--device` | `cuda` | `cuda` or `cpu` |
| `--compute-type` | `float16` | Precision (`float16`, `int8_float16`, `int8`) |
| `--phrase-pause` | `0.6` | Silence duration (seconds) before finalizing phrase |
| `--min-phrase-sec` | `0.4` | Minimum audio length to transcribe |
| `--min-speech-ms` | `200.0` | Minimum active voice duration in ms before transcribing |
| `--max-phrase-sec` | `10.0` | Maximum continuous phrase duration before splitting |
| `--silence-save-sec`| `3.0` | Idle silence before saving session WAV file |
| `--delay` | `12` | `xdotool` typing delay per character (ms) |
| `--language` | `en` | Spoken language code |
| `--initial-prompt` | `Dictation text.` | Initial prompt to guide casing and punctuation |
| `--recordings-dir` | `~/Music/whisper-recordings` | Directory where session WAV files are stored |