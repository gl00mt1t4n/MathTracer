"""Rebuild examples/gallery.png: each image beside its uncapped trace and two 256-equation drawings.

uv run python examples/gallery.py
"""

import time
from pathlib import Path

import cv2
import numpy as np

from mathtracer import search
from mathtracer.lang import Program
from mathtracer.score import fidelity, target
from mathtracer.trace import crop_bars, trace

HERE = Path(__file__).parent
K = 256
TILE_H = 288


def tile(img: np.ndarray, label: str) -> np.ndarray:
    img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR) if img.ndim == 2 else img
    img = cv2.resize(img, (round(img.shape[1] * TILE_H / img.shape[0]), TILE_H), interpolation=cv2.INTER_AREA)
    img = cv2.copyMakeBorder(img, 26, 4, 4, 4, cv2.BORDER_CONSTANT, value=(40, 40, 40))
    cv2.putText(img, label, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    return img


def drawing(program: Program) -> np.ndarray:
    return np.where(program.render(), 0, 255).astype(np.uint8)


def main() -> None:
    rows = []
    for path in sorted((HERE / "images").iterdir()):
        bgr = crop_bars(cv2.imread(str(path)))
        start = time.perf_counter()
        full = trace(bgr)
        secs = time.perf_counter() - start
        t = target(bgr)
        capped = search.budget(t, K)
        greedy = search.greedy(target(bgr, edges=False), K)
        rows.append(
            [
                tile(bgr, path.stem),
                tile(drawing(full), f"uncapped: {full.lines} equations, {secs:.1f} s"),
                tile(drawing(capped), f"budget k={K}: fidelity {fidelity(capped.text(), t, K).fidelity:.2f}"),
                tile(drawing(greedy), f"greedy k={K}: fidelity {fidelity(greedy.text(), t, K).fidelity:.2f}"),
            ]
        )
        print(path.name, full.lines)  # noqa: T201
    width = max(sum(t.shape[1] for t in row) for row in rows)
    lines = [np.hstack(row) for row in rows]
    lines = [
        cv2.copyMakeBorder(r, 0, 4, 0, width - r.shape[1], cv2.BORDER_CONSTANT, value=(40, 40, 40)) for r in lines
    ]
    cv2.imwrite(str(HERE / "gallery.png"), np.vstack(lines))


if __name__ == "__main__":
    main()
