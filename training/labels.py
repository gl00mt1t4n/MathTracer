"""Local image labels for the text drawing format; the ordinary tracer is unchanged."""

from collections import defaultdict
from collections.abc import Iterator
from itertools import chain

import cv2
import numpy as np

from mathtracer.fills import quantize
from mathtracer.trace import fit, layers, walk
from training.drawing import (
    CANVAS_SIZE,
    MAX_PALETTE,
    Edge,
    Point,
    Ring,
    _area2,
    _cross,
    _inside,
    _mid,
    _stroke_latex,
)


def _boundaries(labels: np.ndarray, background: int, dx: int, dy: int) -> dict[int, list[Edge]]:
    """Merge each collinear shared boundary once, keeping all incident junctions."""
    h, _ = labels.shape
    pad = np.pad(labels.astype(np.int16), 1, constant_values=-1)
    above, below = pad[:-1, 1:-1], pad[1:, 1:-1]
    left, right = pad[1:-1, :-1], pad[1:-1, 1:]
    hor, ver = above != below, left != right
    west, east = np.pad(hor, ((0, 0), (1, 0))), np.pad(hor, ((0, 0), (0, 1)))
    north, south = np.pad(ver, ((1, 0), (0, 0))), np.pad(ver, ((0, 1), (0, 0)))
    hstraight = west & east & ~(north | south)
    vstraight = north & south & ~(west | east)
    out: dict[int, list[Edge]] = defaultdict(list)

    def add(a: Point, b: Point, inside: int, outside: int) -> None:
        if inside not in (-1, background):
            out[inside].append((a, b))
        if outside not in (-1, background):
            out[outside].append((b, a))

    for (r, x), (_, z) in zip(np.argwhere(hor & ~hstraight[:, :-1]), np.argwhere(hor & ~hstraight[:, 1:]), strict=True):
        y = h - int(r) + dy
        add((int(x) + dx, y), (int(z) + 1 + dx, y), int(above[r, x]), int(below[r, x]))
    ver = ver.T
    for (c, y), (_, z) in zip(np.argwhere(ver & ~vstraight[:-1].T), np.argwhere(ver & ~vstraight[1:].T), strict=True):
        x = int(c) + dx
        add((x, h - int(y) + dy), (x, h - int(z) - 1 + dy), int(right[y, c]), int(left[y, c]))
    return out


def _rings(edges: list[Edge]) -> Iterator[Ring]:
    outgoing: dict[Point, list[Point]] = defaultdict(list)
    for a, b in edges:
        outgoing[a].append(b)
    while outgoing:
        start = prev = at = next(iter(outgoing))
        path: list[Point] = []
        positions: dict[Point, int] = {}
        while True:
            if at in positions:
                # Pinches become simple rings meeting at a vertex, not a
                # self-touching polygon. Keep walking the same directed cycle.
                index = positions[at]
                yield tuple(path[index:])
                for point in path[index:]:
                    del positions[point]
                del path[index:]
                if at == start:
                    break
            positions[at] = len(path)
            path.append(at)
            choices = outgoing[at]
            if len(choices) == 1:
                nxt = choices.pop()
                del outgoing[at]
            else:
                # Keep the color on the left, including at diagonal contacts.
                nxt = max(choices, key=lambda b: _cross(prev, at, b))
                choices.remove(nxt)
            prev, at = at, nxt


def _flat(ring: Ring) -> list[int]:
    return list(chain.from_iterable(ring))


def label_from_palette(labels: np.ndarray, palette: list[str], *, strokes: list[str] | None = None) -> dict:
    """Encode a centered top-down palette grid exactly, with strokes already in canvas coordinates."""
    if (labels.ndim != 2 or not all(1 <= side <= CANVAS_SIZE for side in labels.shape)
            or labels.dtype.kind not in "iu" or not 1 <= len(palette) <= MAX_PALETTE
            or labels.min() < 0 or labels.max() >= len(palette)):
        raise ValueError("invalid palette grid")
    h, w = labels.shape
    dx, dy = (CANVAS_SIZE - w) // 2, (CANVAS_SIZE - h) // 2
    background = int(np.argmax(np.bincount(labels.ravel().astype(np.intp))))
    fills = [[background, [dx, dy, dx + w, dy, dx + w, dy + h, dx, dy + h]]]
    for color, edges in sorted(_boundaries(labels, background, dx, dy).items()):
        ranked = [(_area2(ring), ring) for ring in _rings(edges)]
        outers = sorted(((area, ring) for area, ring in ranked if area > 0), key=lambda pair: pair[0])
        regions = [[color, _flat(ring)] for _, ring in outers]
        for area, hole in ranked:
            if area < 0:
                probe = _mid(hole[0], hole[1])
                i = next(i for i, (_, ring) in enumerate(outers) if _inside(probe, ring))
                regions[i].append(_flat(hole))
        fills.extend(regions)
    return {"palette": list(palette), "fills": fills, "strokes": [] if strokes is None else list(strokes)}


def trace_label(bgr: np.ndarray) -> dict:
    """Resize BGR uint8 art into the fixed canvas, then label fills and missed ink."""
    if bgr.ndim != 3 or bgr.shape[2] != 3 or bgr.dtype != np.uint8 or not all(bgr.shape[:2]):
        raise ValueError("expected a nonempty BGR uint8 image")
    h, w = bgr.shape[:2]
    scale = CANVAS_SIZE / max(h, w)
    w, h = max(1, round(w * scale)), max(1, round(h * scale))
    image = cv2.resize(bgr, (w, h), interpolation=cv2.INTER_AREA)
    labels, colors = quantize(image)
    palette = ["#" + "".join(f"{c:02x}" for c in row[::-1]) for row in colors]

    # Trace only darker ink that a palette fill did not already capture.
    _, _, detail = layers(image, long_side=CANVAS_SIZE, edges=False)
    value = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    target = cv2.cvtColor(colors[None], cv2.COLOR_BGR2GRAY)[0].astype(np.int16)
    dx, dy = (CANVAS_SIZE - w) // 2, (CANVAS_SIZE - h) // 2
    strokes = {}
    for path in walk(detail & (target[labels] - value >= 24)):
        path = path + (dx, dy)
        lines = fit(path)
        try:
            for line in lines:
                _stroke_latex(line)
        except ValueError:
            # Keep boundary ink even if its interpolating polynomial overshoots.
            points = cv2.approxPolyDP(path.astype(np.int32), 1.2, False).reshape(-1, 2)
            lines = [line for a, b in zip(points[:-1], points[1:], strict=True) for line in fit(np.stack((a, b)))]
        strokes.update(dict.fromkeys(lines))
    return label_from_palette(labels, palette, strokes=list(strokes))
