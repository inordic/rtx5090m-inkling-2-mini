#!/bin/bash
# Install and start the serving unit (736K context, 4-bit KV, images). The first start calibrates NInfer's
# routes for the card (1-3 minutes) and keeps the profile under root's home.
set -euo pipefail
HERE=$(cd "$(dirname "$0")/.." && pwd)
install -m 644 "$HERE"/config/systemd/inkling2-mini-ninfer.service /etc/systemd/system/
systemctl daemon-reload
systemctl start inkling2-mini-ninfer
for i in $(seq 1 150); do curl -sf localhost:8080/health >/dev/null && break; sleep 2; done
curl -s localhost:8080/v1/models | head -c 300; echo
echo "Enable at boot with: systemctl enable inkling2-mini-ninfer"
