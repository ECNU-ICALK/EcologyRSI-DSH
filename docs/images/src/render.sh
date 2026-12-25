#!/usr/bin/env bash
set -euo pipefail

CHROME="/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
OUT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"

if [[ ! -x "$CHROME" ]]; then
  echo "ERROR: Google Chrome not found at $CHROME" >&2
  exit 1
fi

render_one() {
  local html_name="$1"
  local out_name="$2"
  local width="$3"
  local height="$4"
  local src_path="$SCRIPT_DIR/$html_name"
  local out_path="$OUT_DIR/$out_name"

  echo "Rendering $out_name (${width}x${height} @2x)..."
  "$CHROME" \
    --headless=new \
    --disable-gpu \
    --force-device-scale-factor=2 \
    --hide-scrollbars \
    --virtual-time-budget=2000 \
    --window-size="${width},${height}" \
    --screenshot="$out_path" \
    "file://${src_path}" >/dev/null 2>&1
}

render_one "fig1.html" "fig1-system-architecture.png" 1460 900
render_one "fig2.html" "fig2-mode-a-vs-mode-b.png" 1460 895
render_one "fig3.html" "fig3-domains-and-protocol.png" 1460 875
render_one "fig4.html" "fig4-results-story.png" 1460 870

/usr/bin/python3 - "$OUT_DIR" <<'PY'
import os, sys
from PIL import Image

out_dir = sys.argv[1]
files = [
    "fig1-system-architecture.png",
    "fig2-mode-a-vs-mode-b.png",
    "fig3-domains-and-protocol.png",
    "fig4-results-story.png",
]
for f in files:
    p = os.path.join(out_dir, f)
    im = Image.open(p)
    w, h = im.size
    ratio = w / h
    kb = os.path.getsize(p) / 1024.0
    # Flatten RGBA -> opaque RGB on pure white so dark mode never gets unexpected alpha
    if im.mode == "RGBA":
        bg = Image.new("RGB", (w, h), (255, 255, 255))
        bg.paste(im, mask=im.split()[3])
        bg.save(p, format="PNG", optimize=True)
        im = Image.open(p)
        kb = os.path.getsize(p) / 1024.0
    print(f"{f}: {w}x{h} (ratio {ratio:.2f}:1) mode={im.mode} size={kb:.1f} KB")
PY
