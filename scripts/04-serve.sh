#!/bin/bash
# Install and start a serving unit. PROFILE=ninfer-1m (default, what we run: 1M context, experts in host RAM)
# or PROFILE=ninfer (736K, experts on the GPU, 6% faster short chats). The first start calibrates NInfer's
# routes for the card (1-3 minutes) and keeps the profile under root's home.
set -euo pipefail
HERE=$(cd "$(dirname "$0")/.." && pwd)
PROFILE=${PROFILE:-ninfer-1m}
UNIT=inkling2-mini-$PROFILE.service
install -m 644 "$HERE"/config/systemd/inkling2-mini-*.service /etc/systemd/system/
systemctl daemon-reload
systemctl start $UNIT
for i in $(seq 1 150); do curl -sf localhost:8080/health >/dev/null && break; sleep 2; done
curl -s localhost:8080/v1/models | head -c 300; echo
echo "Started $UNIT. Start at boot with: systemctl enable $UNIT"
