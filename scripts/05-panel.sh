#!/bin/bash
# Optional web panel: a NInfer web UI (Node.js, no npm packages) at its 0.1.0 release, with this repo's
# NInfer-all compatibility patch. PANEL_SRC is a git checkout of the panel (not part of this repo).
#   PANEL_SRC=/path/to/ninfer-webui PANEL_REV=<0.1.0 commit> PANEL_IP=<this host's address> scripts/05-panel.sh
# Listens on 8081 (monitor, no sign-in) and 8443 (HTTPS sign-in and chat). Needs LXC nesting (DynamicUser sandbox).
set -euo pipefail
HERE=$(cd "$(dirname "$0")/.." && pwd)
: "${PANEL_SRC:?a checkout of the panel}"; : "${PANEL_REV:?the panel commit to deploy}"; : "${PANEL_IP:?this host's address}"
NODE=v22.23.3; SHA=df450af89261115ef9f9e3830c3eeb2cc9213b63c720b1af623cb5dcbe2e02de
install -d /opt/ninfer-ui/app /opt/ninfer-ui/runtime /etc/ninfer-ui/tls /etc/systemd/system/ninfer-ui.service.d
cd /tmp && curl -fsSLO https://nodejs.org/dist/$NODE/node-$NODE-linux-x64.tar.xz
echo "$SHA  node-$NODE-linux-x64.tar.xz" | sha256sum -c -
tar -xJf node-$NODE-linux-x64.tar.xz -C /opt/ninfer-ui/runtime --strip-components=1 && rm node-$NODE-linux-x64.tar.xz
git -C "$PANEL_SRC" archive --format=tar "$PANEL_REV" | tar -x -C /opt/ninfer-ui/app
cd /opt/ninfer-ui/app && patch -p1 < "$HERE"/patches/ninfer-webui/0001-ninfer-all-compatibility.patch
for f in web/*.js service/*.mjs; do /opt/ninfer-ui/runtime/bin/node --check "$f"; done
install -m 644 "$HERE"/config/ninfer-ui/ninfer-ui.service /etc/systemd/system/
install -m 644 "$HERE"/config/ninfer-ui/ninfer-ui.service.d/*.conf /etc/systemd/system/ninfer-ui.service.d/
chmod 700 /etc/ninfer-ui/tls
[ -f /etc/ninfer-ui/tls/cert.pem ] || openssl req -x509 -newkey ec -pkeyopt ec_paramgen_curve:prime256v1 -nodes -days 1095 \
  -subj "/CN=inkling2-mini" -addext "subjectAltName=IP:$PANEL_IP,DNS:inkling2-mini" \
  -keyout /etc/ninfer-ui/tls/key.pem -out /etc/ninfer-ui/tls/cert.pem 2>/dev/null
chmod 600 /etc/ninfer-ui/tls/*.pem
systemctl daemon-reload && systemctl enable --now ninfer-ui && sleep 3
curl -s http://127.0.0.1:8081/health; echo
echo "First admin password: cat /var/lib/private/ninfer-ui/initial-admin-password (change it at first sign-in)"
