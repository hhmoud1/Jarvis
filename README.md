# Jarvis

A home voice assistant: a MacBook Pro "hub" brain (local Qwen3.5-9B via
Ollama + Anthropic Claude for harder queries) and Raspberry Pi 5 "satellite"
nodes in each room (wake word + mic/speaker), talking to each other over the
Wyoming protocol - the same plumbing Home Assistant's voice satellites use,
minus Home Assistant itself.

See `home_jarvis_assistant_86da30f9.plan.md` (gitignored, local only) for
the full planning discussion.

## Architecture

```
Pi satellite (wyoming-satellite + openWakeWord "hey jarvis", listens on :10600)
        ^
        |  Wyoming protocol (hub dials IN to the satellite)
        |
Mac hub (shared/server.py) -> STT (faster-whisper) -> router -> {local Qwen3.5-9B | Claude}
                                                               -> TTS (ElevenLabs, Piper fallback)
```

If the Mac hub is asleep/away, `satellite/supervisor.py` (running on the Pi)
notices and starts a slim, cloud-only fallback brain locally on the Pi
instead - see `shared/server.py`'s module docstring for exactly how that
handoff works.

## Repo layout

- `shared/` - the actual AI pipeline (STT, local/cloud LLM clients + tool
  calling, TTS, conversation memory, the Wyoming client logic). Used by both
  the Mac hub and the Pi-local fallback service.
- `hub/` - Mac hub entrypoint + config.
- `satellite/` - Pi provisioning (`install.sh`), the resilience supervisor,
  and the Pi-local fallback service (`fallback_service/`).
- `cli/` - test harnesses that don't require any real hardware (see below).

## Setup: Mac hub

1. Install [Ollama](https://ollama.com) and pull the local model:

   ```bash
   ollama pull robit/qwen3.5-9b-r7-research:q4km
   ```

2. Create a virtualenv and install dependencies:

   ```bash
   python3 -m venv .venv
   .venv/bin/pip install -r requirements.txt
   ```

3. Copy `.env.example` to `.env` and fill in `ANTHROPIC_API_KEY`,
   `ELEVENLABS_API_KEY`, and `ELEVENLABS_VOICE_ID` (grab a voice ID from
   your ElevenLabs account).

4. (Optional but recommended) Set up the local Piper TTS fallback for when
   ElevenLabs is unreachable: install the `piper` binary and download a
   voice from the [Piper voices list](https://github.com/rhasspy/piper/blob/master/VOICES.md),
   then set `piper_model_path` in `hub/config.yaml`.

5. Edit `hub/config.yaml`: add your Pi's address under `satellites:` once
   it's provisioned (see below).

6. Run it:

   ```bash
   .venv/bin/python -m hub.run
   ```

## Setup: Pi satellite (bedroom, etc)

1. Flash **64-bit Raspberry Pi OS Lite** to the Pi, enable SSH, plug in a
   USB microphone and USB speaker.
2. Copy the repo (or just `satellite/` and `shared/`) to the Pi, or `git
   clone` it there.
3. Create `~/jarvis-satellite/.env` on the Pi from
   `satellite/fallback_service/.env.example` with the same Anthropic/
   ElevenLabs keys as the Mac.
4. Run, with `HUB_HOST` set to your Mac's hostname (its Bonjour name, e.g.
   `My-MacBook-Pro.local`, works fine on the LAN):

   ```bash
   HUB_HOST=your-mac.local ./satellite/install.sh
   ```

5. Run `arecord -l` / `aplay -l` on the Pi and edit
   `/etc/systemd/system/wyoming-satellite.service` if the `plughw:CARD=...`
   device names don't match your USB mic/speaker.
6. Add this Pi's address to `hub/config.yaml` on the Mac, e.g.:

   ```yaml
   satellites:
     - name: bedroom
       uri: "tcp://<pi-ip-or-mdns-name>.local:10600"
   ```

## Testing without any hardware

Two harnesses in `cli/` exercise the pipeline without a Pi, microphone, or
speaker:

```bash
# Text in, text + saved .wav out - tests STT-independent LLM/TTS/memory logic
.venv/bin/python -m cli.chat

# Full protocol test: fakes being a wyoming-satellite, feeds the hub a WAV
# recording as the "spoken command", saves the hub's spoken reply
.venv/bin/python -m cli.mock_satellite --wav some_16khz_mono_speech.wav
```

## Current status / known limitations

- The local-vs-cloud router (`shared/llm/router.py`) is a keyword/length
  heuristic for now. A documented next step is letting Qwen3.5-9B decide for
  itself via an `escalate_to_cloud` tool call instead.
- Satellite discovery is a static list in `hub/config.yaml`. wyoming-satellite
  advertises itself via zeroconf/mDNS by default, so auto-discovery on the
  hub side is a natural follow-up instead of hardcoding addresses.
- `satellite/install.sh` and the systemd units are written from reading
  `wyoming-satellite`'s actual source, but haven't been run against real Pi
  hardware yet - the audio device names (`arecord -D plughw:...`) will need
  adjusting to match your actual USB mic/speaker.
- Only one tool is wired up so far (`get_current_time`, in
  `shared/llm/tools.py`) - add more there (weather, smart-home control) as
  you go.
