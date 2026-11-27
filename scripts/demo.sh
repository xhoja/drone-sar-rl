#!/usr/bin/env bash
# Start the Mission Control web app for a live demo and open it in the browser.
# Works offline: every library, font and photo is served from the repository (webapp/static/vendor, webapp/thumbs).
#
#   bash scripts/demo.sh            # http://localhost:8001 (home page)
#   PORT=8010 bash scripts/demo.sh  # another port
#
# Ctrl+C stops the server. If the app is already running on the port, the script only opens the browser.
set -euo pipefail
cd "$(dirname "$0")/.."
PORT="${PORT:-8001}"
URL="http://localhost:${PORT}/"
PY="${PYTHON:-python}"

open_browser() { [ -n "${NO_BROWSER:-}" ] && return 0; if command -v open >/dev/null; then open "$1"; elif command -v xdg-open >/dev/null; then xdg-open "$1"; fi; }

if curl -sf "http://localhost:${PORT}/api/meta" >/dev/null 2>&1; then
  echo "Mission Control is already running: ${URL}"
  open_browser "$URL"
  exit 0
fi

# readiness report: what the demo can do on this machine
"$PY" - <<'EOF'
from pathlib import Path
w = Path("webapp")
ov, det = list((w / "models/overview").glob("*/fold*.pt")), list((w / "models/detector").glob("fold*.pt"))
thumbs, samples = list((w / "thumbs").glob("*.jpg")), list((w / "samples").glob("test_*.jpg"))
ok = lambda b: "ok " if b else "-- "
print(ok(len(ov) == 15 and len(det) == 5) + f"model weights   {len(ov)} overview + {len(det)} detector (photo analysis needs 15 + 5)")
print(ok(len(thumbs) == 101) + f"test photos     {len(thumbs)} of 101 sharp thumbnails")
print(ok(len(samples) == 8) + f"sample photos   {len(samples)} of 8 for the analyse demo")
print(ok((w / "static/vendor/tailwind-3.4.5.js").exists()) + "offline assets  Tailwind, fonts, Three.js vendored")
EOF

"$PY" -m uvicorn webapp.main:app --port "$PORT" --log-level warning &
SERVER=$!
trap 'kill $SERVER 2>/dev/null; echo; echo "Mission Control stopped."' EXIT INT TERM

for _ in $(seq 1 60); do  # the first start loads the agents and episode data (a few seconds)
  if curl -sf "http://localhost:${PORT}/api/meta" >/dev/null 2>&1; then break; fi
  if ! kill -0 "$SERVER" 2>/dev/null; then echo "server failed to start"; exit 1; fi
  sleep 0.5
done
echo "Mission Control: ${URL}   (Ctrl+C to stop)"
open_browser "$URL"
wait "$SERVER"
