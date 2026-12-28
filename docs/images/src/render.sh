#!/usr/bin/env bash
set -euo pipefail

CHROME="/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
OUT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
SCALE="${SCALE:-2.5}"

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

  echo "Rendering $out_name (${width}x${height} @${SCALE}x)..."
  "$CHROME" \
    --headless=new \
    --disable-gpu \
    --force-device-scale-factor="${SCALE}" \
    --hide-scrollbars \
    --virtual-time-budget=2000 \
    --window-size="${width},${height}" \
    --screenshot="$out_path" \
    "file://${src_path}" >/dev/null 2>&1
}

TARGETS=("$@")
if [[ ${#TARGETS[@]} -eq 0 ]]; then
  TARGETS=("fig1" "fig2" "fig3" "fig4" "fig5" "fig6" "fig7" "fig8")
fi

RENDERED_FILES=()
for t in "${TARGETS[@]}"; do
  case "$t" in
    fig1)
      render_one "fig1.html" "fig1-system-architecture.png" 1200 696
      RENDERED_FILES+=("fig1-system-architecture.png")
      ;;
    fig2)
      render_one "fig2.html" "fig2-mode-a-vs-mode-b.png" 1200 696
      RENDERED_FILES+=("fig2-mode-a-vs-mode-b.png")
      ;;
    fig3)
      render_one "fig3.html" "fig3-domains-and-protocol.png" 1200 696
      RENDERED_FILES+=("fig3-domains-and-protocol.png")
      ;;
    fig4)
      render_one "fig4.html" "fig4-results-story.png" 1200 800
      RENDERED_FILES+=("fig4-results-story.png")
      ;;
    fig5)
      render_one "fig5.html" "fig5-evolution-trajectories.png" 1200 800
      RENDERED_FILES+=("fig5-evolution-trajectories.png")
      ;;
    fig6)
      render_one "fig6.html" "fig6-external-baselines-leaderboard.png" 1200 860
      RENDERED_FILES+=("fig6-external-baselines-leaderboard.png")
      ;;
    fig7)
      render_one "fig7.html" "fig7-latest-benchmark-comparison.png" 1200 770
      RENDERED_FILES+=("fig7-latest-benchmark-comparison.png")
      ;;
    fig8)
      render_one "fig8.html" "fig8-latest-pareto-frontier.png" 1200 540
      RENDERED_FILES+=("fig8-latest-pareto-frontier.png")
      ;;
    *)
      echo "ERROR: Unknown figure target '$t' (expected fig1..fig8)" >&2
      exit 1
      ;;
  esac
done

/usr/bin/python3 - "$OUT_DIR" "${RENDERED_FILES[@]}" <<'PY'
import os, sys
from PIL import Image

out_dir = sys.argv[1]
files = sys.argv[2:]
for f in files:
    p = os.path.join(out_dir, f)
    im = Image.open(p)
    w, h = im.size
    ratio = w / h
    if im.mode == "RGBA":
        bg = Image.new("RGB", (w, h), (255, 255, 255))
        bg.paste(im, mask=im.split()[3])
        bg.save(p, format="PNG", optimize=True)
        im = Image.open(p)
    # Check outer border pixels are clean white (zero clipping)
    px = im.load()
    corners = [px[2, 2], px[w - 3, 2], px[2, h - 3], px[w - 3, h - 3]]
    white_ok = all(c == (255, 255, 255) for c in corners)
    kb = os.path.getsize(p) / 1024.0
    print(f"{f}: {w}x{h} (ratio {ratio:.2f}:1) mode={im.mode} white_border={white_ok} size={kb:.1f} KB")
PY
