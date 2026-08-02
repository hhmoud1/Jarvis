#!/usr/bin/env bash
# Provisioning script for the Raspberry Pi 5 satellite (bedroom, etc).
#
# Run this ON THE PI, over SSH, after flashing 64-bit Raspberry Pi OS Lite
# and plugging in a USB microphone + USB speaker. NOT for the Mac.
#
# `wyoming-satellite` runs as a small server that listens for a connection
# (see shared/server.py's docstring for why) - it does NOT need to know the
# Mac hub's address at all. Both the Mac hub and the Pi-local fallback
# service dial *in* to it; whichever one is currently allowed to run holds
# the connection.
#
# What this sets up:
#   1. wyoming-satellite    - mic capture / speaker playback, listens locally on :10600
#   2. wyoming-openwakeword - local "hey jarvis" wake word detection (pretrained model)
#   3. jarvis-fallback      - our own slim, cloud-only brain (Claude + tiny local Whisper +
#                             ElevenLabs/Piper), dials the satellite over loopback
#   4. jarvis-supervisor    - health-checks the Mac hub's heartbeat and starts/stops (3)
#                             so the fallback only runs while the hub is unreachable
#
# You MUST create $INSTALL_DIR/.env (see fallback_service/.env.example) and
# set HUB_HOST below before running this.

set -euo pipefail

HUB_HOST="${HUB_HOST:-jarvis-hub.local}"          # mDNS name or IP of the Mac hub
HUB_HEARTBEAT_PORT="${HUB_HEARTBEAT_PORT:-10750}" # must match hub/config.yaml
WAKE_PORT="${WAKE_PORT:-10400}"
SATELLITE_PORT="${SATELLITE_PORT:-10600}"
INSTALL_DIR="${INSTALL_DIR:-$HOME/jarvis-satellite}"

echo "==> Installing system dependencies"
sudo apt-get update
sudo apt-get install --no-install-recommends -y \
  git python3-venv python3-pip alsa-utils libopenblas0 rsync

echo "==> Creating $INSTALL_DIR"
mkdir -p "$INSTALL_DIR"
cd "$INSTALL_DIR"
python3 -m venv .venv
.venv/bin/pip install --upgrade pip wheel setuptools

echo "==> Installing wyoming-satellite + wyoming-openwakeword"
.venv/bin/pip install \
  wyoming-satellite \
  wyoming-openwakeword \
  pysilero-vad

echo "==> Installing Jarvis fallback service dependencies"
.venv/bin/pip install \
  wyoming anthropic ollama elevenlabs faster-whisper python-dotenv PyYAML

echo "==> Copying shared pipeline + fallback service code"
rsync -a --exclude ".venv" "$(dirname "$0")/../shared" "$INSTALL_DIR/"
rsync -a --exclude ".venv" "$(dirname "$0")/fallback_service" "$INSTALL_DIR/"
rsync -a "$(dirname "$0")/supervisor.py" "$INSTALL_DIR/"

echo "==> Writing systemd units"
sudo tee /etc/systemd/system/wyoming-openwakeword.service > /dev/null <<EOF
[Unit]
Description=Jarvis wake word (hey jarvis, local detection)
After=network.target

[Service]
Type=simple
ExecStart=$INSTALL_DIR/.venv/bin/python3 -m wyoming_openwakeword \\
  --uri 'tcp://127.0.0.1:${WAKE_PORT}' \\
  --preload-model 'hey_jarvis'
Restart=always
RestartSec=3

[Install]
WantedBy=multi-user.target
EOF

sudo tee /etc/systemd/system/jarvis-fallback.service > /dev/null <<EOF
[Unit]
Description=Jarvis cloud-only fallback brain (runs locally on this Pi)
After=network.target

[Service]
Type=simple
WorkingDirectory=$INSTALL_DIR
ExecStart=$INSTALL_DIR/.venv/bin/python3 -m fallback_service.run
Restart=always
RestartSec=3

[Install]
WantedBy=multi-user.target
EOF

sudo tee /etc/systemd/system/jarvis-supervisor.service > /dev/null <<EOF
[Unit]
Description=Jarvis hub/fallback health-check supervisor
After=network.target

[Service]
Type=simple
WorkingDirectory=$INSTALL_DIR
Environment=HUB_HOST=${HUB_HOST}
Environment=HUB_HEARTBEAT_PORT=${HUB_HEARTBEAT_PORT}
ExecStart=$INSTALL_DIR/.venv/bin/python3 supervisor.py
Restart=always
RestartSec=3

[Install]
WantedBy=multi-user.target
EOF

# jarvis-fallback is deliberately NOT enabled here - supervisor.py starts it
# only when the Mac hub is unreachable.
sudo tee /etc/systemd/system/wyoming-satellite.service > /dev/null <<EOF
[Unit]
Description=Jarvis satellite (mic capture / speaker playback)
After=network.target wyoming-openwakeword.service

[Service]
Type=simple
ExecStart=$INSTALL_DIR/.venv/bin/wyoming-satellite \\
  --name "jarvis-bedroom" \\
  --uri "tcp://0.0.0.0:${SATELLITE_PORT}" \\
  --mic-command "arecord -D plughw:CARD=Device,DEV=0 -r 16000 -c 1 -f S16_LE -t raw" \\
  --snd-command "aplay -D plughw:CARD=Device,DEV=0 -r 22050 -c 1 -f S16_LE -t raw" \\
  --wake-uri "tcp://127.0.0.1:${WAKE_PORT}" \\
  --wake-word-name "hey_jarvis"
Restart=always
RestartSec=3

[Install]
WantedBy=multi-user.target
EOF

echo "==> Enabling services"
sudo systemctl daemon-reload
sudo systemctl enable --now wyoming-openwakeword jarvis-supervisor wyoming-satellite
sudo systemctl enable jarvis-fallback   # started on-demand by the supervisor, not at boot

cat <<MSG

==> Done.

IMPORTANT - things you will almost certainly need to tweak on real hardware:
  - `arecord -D plughw:CARD=Device,DEV=0 ...` / `aplay -D plughw:CARD=Device,DEV=0 ...`
    Run `arecord -l` and `aplay -l` on the Pi to find your actual USB mic/speaker
    card names and swap them in here (or re-run with different env vars and
    edit /etc/systemd/system/wyoming-satellite.service directly).
  - Make sure `hub/config.yaml` on the Mac points at this Pi's address/mDNS
    name on port ${SATELLITE_PORT}, and that the Mac's heartbeat listener
    (hub/config.yaml -> heartbeat_port, default ${HUB_HEARTBEAT_PORT}) is
    reachable from the Pi - that's what jarvis-supervisor checks.
  - Check `journalctl -u jarvis-supervisor -f` the first time to confirm it
    correctly starts/stops jarvis-fallback as you take the Mac on/offline.

MSG
