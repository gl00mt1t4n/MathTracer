"""mathtracer IMAGE [--out DIR] [--long-side PX] [--tol PX] [--budget K [--method budget|greedy]]

Writes DIR/equations.txt (one Desmos LaTeX equation per line), DIR/graph.html (the live Desmos graph; open it in a
browser) and DIR/preview.png (the image beside the local render). Without --budget the trace is uncapped; with it the
drawing keeps at most K equations, chosen by the frontier `budget` search or the hatching `greedy` search.
"""

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np

from mathtracer import search
from mathtracer.fills import expressions, quantize
from mathtracer.lang import desmos
from mathtracer.score import fidelity, score, target
from mathtracer.trace import LONG_SIDE, TOL, crop_bars, trace

DESMOS_DEMO_KEY = "dcb31709b452b1cf9dc26972add0fda6"  # Desmos's documented public demo key
HTML = """<!doctype html><meta charset="utf-8"><title>{title}</title>
<style>html,body,#calc{{margin:0;width:100%;height:100%}}</style>
<div id="calc"></div>
<script src="https://www.desmos.com/api/v1.11/calculator.js?apiKey={key}"></script>
<script>
const calc = Desmos.GraphingCalculator(document.getElementById("calc"),
  {{expressionsCollapsed: true, showGrid: false, showXAxis: false, showYAxis: false}});
calc.setMathBounds({{left: 0, right: {w}, bottom: 0, top: {h}}});
calc.setExpressions({expressions});
</script>
"""


def main() -> None:
    ap = argparse.ArgumentParser(description="Turn an image into Desmos equations.")
    ap.add_argument("image", type=Path)
    ap.add_argument("--out", type=Path, help="output folder (default: out/<image name>)")
    ap.add_argument("--long-side", type=int, default=LONG_SIDE, help="graph size in px of the longer side")
    ap.add_argument("--tol", type=float, default=TOL, help="max px a curve may stray from the traced line")
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--budget", type=int, help="keep at most this many equations")
    mode.add_argument("--color", action="store_true", help="fill color regions behind the uncapped trace")
    ap.add_argument("--method", choices=("budget", "greedy"), default="budget", help="search used with --budget")
    a = ap.parse_args()
    bgr = cv2.imread(str(a.image))
    if bgr is None:
        ap.error(f"cannot read {a.image}")
    bgr = crop_bars(bgr)
    out = a.out or Path("out") / a.image.stem
    out.mkdir(parents=True, exist_ok=True)

    start = time.perf_counter()
    if a.budget is None:
        program, note = trace(bgr, a.long_side, a.tol), "uncapped"
    else:
        t = target(bgr, a.long_side, edges=a.method == "budget")
        program = getattr(search, a.method)(t, a.budget)
        f = fidelity(program.text(), t, a.budget).fidelity
        note = f"{a.method} k={a.budget}, score {score(program.inks(), t)[0]:.3f}, fidelity {f:.3f}"
    latex = [desmos(line) for line in program.text().splitlines()]
    w, h = program.canvas.width, program.canvas.height
    source = cv2.resize(bgr, (w, h), interpolation=cv2.INTER_AREA)
    ink = program.render()
    if a.color:
        labels, palette = quantize(source)
        fills = expressions(labels, palette)
        strokes = [{"latex": line, "color": "#000000", "lineWidth": 1.5} for line in latex]
        graph = json.dumps([dict(e, id=f"e{i}") for i, e in enumerate(fills + strokes)])
        latex = [str(e["latex"]) for e in fills] + latex
        drawn = palette[labels]
        drawn[ink] = 0
        note = "color"
    else:
        graph = (
            json.dumps(latex) + '.map((latex, i) => ({id: "e" + i, latex, color: "#000000", lineWidth: 1.5}))'
        )
        drawn = cv2.cvtColor(np.where(ink, 0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
    (out / "equations.txt").write_text("\n".join(latex) + "\n")
    (out / "graph.html").write_text(
        HTML.format(title=a.image.name, key=DESMOS_DEMO_KEY, w=w, h=h, expressions=graph)
    )
    cv2.imwrite(str(out / "preview.png"), np.hstack([source, drawn]))
    print(f"{len(latex)} equations ({note}) for {w}x{h} in {time.perf_counter() - start:.1f} s -> {out}/")  # noqa: T201


if __name__ == "__main__":
    main()
