"""desmos-tracer IMAGE [--out DIR] [--long-side PX] [--tol PX]

Writes DIR/equations.txt (one Desmos LaTeX equation per line), DIR/graph.html (the live Desmos graph; open it in a
browser) and DIR/preview.png (the image beside the local render).
"""

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np

from desmos_tracer.lang import desmos
from desmos_tracer.trace import LONG_SIDE, TOL, crop_bars, trace

DESMOS_DEMO_KEY = "dcb31709b452b1cf9dc26972add0fda6"  # Desmos's documented public demo key
HTML = """<!doctype html><meta charset="utf-8"><title>{title}</title>
<style>html,body,#calc{{margin:0;width:100%;height:100%}}</style>
<div id="calc"></div>
<script src="https://www.desmos.com/api/v1.11/calculator.js?apiKey={key}"></script>
<script>
const calc = Desmos.GraphingCalculator(document.getElementById("calc"),
  {{expressionsCollapsed: true, showGrid: false, showXAxis: false, showYAxis: false}});
calc.setMathBounds({{left: 0, right: {w}, bottom: 0, top: {h}}});
calc.setExpressions({latex}.map((latex, i) => ({{id: "e" + i, latex, color: "#000000", lineWidth: 1.5}})));
</script>
"""


def main() -> None:
    ap = argparse.ArgumentParser(description="Turn an image into Desmos equations.")
    ap.add_argument("image", type=Path)
    ap.add_argument("--out", type=Path, help="output folder (default: out/<image name>)")
    ap.add_argument("--long-side", type=int, default=LONG_SIDE, help="graph size in px of the longer side")
    ap.add_argument("--tol", type=float, default=TOL, help="max px a curve may stray from the traced line")
    a = ap.parse_args()
    bgr = cv2.imread(str(a.image))
    if bgr is None:
        ap.error(f"cannot read {a.image}")
    bgr = crop_bars(bgr)
    out = a.out or Path("out") / a.image.stem
    out.mkdir(parents=True, exist_ok=True)

    start = time.perf_counter()
    program = trace(bgr, a.long_side, a.tol)
    latex = [desmos(line) for line in program.text().splitlines()]
    w, h = program.canvas.width, program.canvas.height
    (out / "equations.txt").write_text("\n".join(latex) + "\n")
    (out / "graph.html").write_text(
        HTML.format(title=a.image.name, key=DESMOS_DEMO_KEY, w=w, h=h, latex=json.dumps(latex))
    )
    drawn = cv2.cvtColor(np.where(program.render(), 0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
    cv2.imwrite(str(out / "preview.png"), np.hstack([cv2.resize(bgr, (w, h), interpolation=cv2.INTER_AREA), drawn]))
    print(f"{len(latex)} equations for {w}x{h} in {time.perf_counter() - start:.1f} s -> {out}/")  # noqa: T201


if __name__ == "__main__":
    main()
