"""Compile untrusted JSON-ready drawing records to editable Desmos expressions.

The implicit canvas is 128 × 128, with the origin at the bottom left. A fill
is [palette index, outer ring, *holes]; rings are flat integer x/y lists with
implicit closure. Fills paint in list order, then black strokes in curve syntax.
"""

import re
from collections import defaultdict
from collections.abc import Iterator
from itertools import chain, pairwise

import numpy as np

from mathtracer.lang import Canvas, desmos, parse_line

CANVAS_SIZE = 128
MAX_PALETTE = 8
MAX_FILLS = 1024
MAX_VERTICES = 12_288
MAX_STROKES = 512
MAX_POLYGONS = 12_288
_CANVAS = Canvas(CANVAS_SIZE, CANVAS_SIZE)
_COLOR = re.compile(r"#[0-9a-fA-F]{6}")

Point = tuple[int, int]
Ring = tuple[Point, ...]
Edge = tuple[Point, Point]


def _edges(ring: Ring) -> Iterator[Edge]:
    return pairwise(chain(ring, ring[:1]))


def _area2(ring: Ring) -> int:
    return sum(x * v - u * y for (x, y), (u, v) in _edges(ring))


def _inside(point: tuple[float, float], ring: Ring) -> bool:
    x, y = point
    inside = False
    for (a, b), (c, d) in _edges(ring):
        if (b > y) != (d > y) and x < a + (c - a) * (y - b) / (d - b):
            inside = not inside
    return inside


def _mid(a: Point, b: Point) -> tuple[float, float]:
    return (a[0] + b[0]) / 2, (a[1] + b[1]) / 2


def _cross(a: Point, b: Point, c: Point) -> int:
    return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])


def _conflict(a: Point, b: Point, c: Point, d: Point) -> bool:
    left, right = max(min(a[0], b[0]), min(c[0], d[0])), min(max(a[0], b[0]), max(c[0], d[0]))
    bottom, top = max(min(a[1], b[1]), min(c[1], d[1])), min(max(a[1], b[1]), max(c[1], d[1]))
    if left > right or bottom > top:
        return False
    ab_c, ab_d = _cross(a, b, c), _cross(a, b, d)
    if a in (c, d) or b in (c, d):
        return ab_c == ab_d == 0 and (left < right or bottom < top)
    return ab_c * ab_d <= 0 and _cross(c, d, a) * _cross(c, d, b) <= 0


def _ring(raw: object) -> Ring:
    if (not isinstance(raw, list) or not 6 <= len(raw) <= MAX_VERTICES * 2 or len(raw) % 2
            or any(type(n) is not int or not 0 <= n <= CANVAS_SIZE for n in raw)):
        raise ValueError("ring needs at least three bounded integer coordinate pairs")
    ring = tuple(zip(raw[::2], raw[1::2], strict=True))
    if len(set(ring)) != len(ring) or not _area2(ring):
        raise ValueError("ring has repeated vertices or zero area")
    return ring


def _validate_rings(rings: list[Ring]) -> None:
    buckets: dict[tuple[int, int], list[Edge]] = defaultdict(list)
    for ring in rings:
        for a, b in _edges(ring):
            tiles = [
                (i, j)
                for i in range(min(a[0], b[0]) // 8, max(a[0], b[0]) // 8 + 1)
                for j in range(min(a[1], b[1]) // 8, max(a[1], b[1]) // 8 + 1)
            ]
            nearby = {e for tile in tiles for e in buckets[tile]}
            if any(_conflict(a, b, c, d) for c, d in nearby):
                raise ValueError("ring boundaries cross or overlap")
            for tile in tiles:
                buckets[tile].append((a, b))
    outer, *holes = rings
    vertices = [set(ring) for ring in rings]
    boxes = [(min(x), min(y), max(x), max(y)) for x, y in (zip(*r, strict=True) for r in rings)]
    # At a point contact include both incident edges in the containment test.
    for i, hole in enumerate(holes, 1):
        if not _inside(_mid(hole[0], hole[1]), outer):
            raise ValueError("hole is outside its contour")
        x0, y0, x1, y1 = boxes[i]
        for j, other in enumerate(rings):
            u0, v0, u1, v1 = boxes[j]
            if i == j or x1 < u0 or u1 < x0 or y1 < v0 or v1 < y0:
                continue
            touch = vertices[i] & vertices[j]
            probes = (_mid(a, b) for a, b in _edges(hole) if a in touch or b in touch)
            if (j and _inside(_mid(hole[0], hole[1]), other)) or any(_inside(p, other) != (j == 0) for p in probes):
                raise ValueError("hole is outside its contour or overlaps another hole")


def _stroke_latex(line: object) -> str:
    if not isinstance(line, str) or len(line) > 64 or len(line.splitlines()) != 1:
        raise ValueError("stroke must be one bounded curve line")
    parsed = parse_line(line, _CANVAS)
    if parsed is None:
        raise ValueError("malformed or out-of-bounds stroke")
    kind, values = parsed
    if kind == "ellipse":
        x, y, rx, ry = values
        if not (0 <= x - rx <= x + rx <= CANVAS_SIZE and 0 <= y - ry <= y + ry <= CANVAS_SIZE):
            raise ValueError("stroke extends outside the canvas")
    elif len(values) > 4:
        u, v = values[::2], values[1::2]
        if kind == "x":
            u, v = v, u
        curve = np.polynomial.Polynomial.fit(u, v, len(u) - 1, window=[0, 1])
        probes = [u[0], u[-1], *(p.real for p in curve.deriv().roots() if p.imag == 0 and u[0] < p.real < u[-1])]
        ys = curve(probes)
        if np.any((ys < -1e-7) | (ys > CANVAS_SIZE + 1e-7)):
            raise ValueError("stroke extends outside the canvas")
        # A local variable avoids cancellation for narrow curves near an edge.
        var = "x" if kind == "y" else "y"
        t = rf"\left(\frac{{{var}-{u[0]}}}{{{u[-1] - u[0]}}}\right)"
        terms = [
            f"{c:.9f}".rstrip("0").rstrip(".") + (f"{t}^{{{i}}}" if i > 1 else t if i else "")
            for i, c in enumerate(curve.coef) if abs(c) > 1e-9
        ]
        poly = "+".join(terms).replace("+-", "-") or "0"
        return rf"{kind}={poly}\left\{{{u[0]}\le {var}\le {u[-1]}\right\}}"
    return desmos(line)


def _pieces(rings: list[Ring]) -> Iterator[tuple[tuple[float, float], ...]]:
    if len(rings) == 1:
        yield rings[0]
        return
    sides = ((a, b) if a[1] < b[1] else (b, a) for ring in rings for a, b in _edges(ring) if a[1] != b[1])
    levels = sorted({y for ring in rings for _, y in ring})
    # Even/odd spans between vertex heights are convex trapezoids or triangles.
    def x(side: Edge, y: float) -> float:
        (a, b), (c, d) = side
        return (a * (d - y) + c * (y - b)) / (d - b)

    def piece(left: Edge, right: Edge, low: int, high: int) -> tuple[tuple[float, float], ...]:
        corners = ((x(left, low), low), (x(right, low), low), (x(right, high), high), (x(left, high), high))
        return tuple(dict.fromkeys(corners))

    starts = iter(sorted(sides, key=lambda edge: edge[0][1]))
    start = next(starts, None)
    active = []
    spans: dict[tuple[Edge, Edge], int] = {}
    for low, high in pairwise(levels):
        active = [side for side in active if side[1][1] > low]
        while start is not None and start[0][1] == low:
            active.append(start)
            start = next(starts, None)
        active.sort(key=lambda side: x(side, (low + high) / 2))
        next_spans = {pair: spans.pop(pair, low) for pair in zip(active[::2], active[1::2], strict=True)}
        for (left, right), bottom in spans.items():
            yield piece(left, right, bottom, low)
        spans = next_spans
    for (left, right), bottom in spans.items():
        yield piece(left, right, bottom, levels[-1])


def _point(point: tuple[float, float]) -> str:
    return "(" + ",".join(f"{n:.9f}".rstrip("0").rstrip(".") for n in point) + ")"


def compile_drawing(record: object) -> list[dict[str, str | float]]:
    """Reject invalid records with ValueError; return ordered native math and style data."""
    if not isinstance(record, dict) or record.keys() != {"palette", "fills", "strokes"}:
        raise ValueError("drawing needs palette, fills and strokes")
    palette, fills, strokes = (record[k] for k in ("palette", "fills", "strokes"))
    if (not isinstance(palette, list) or not 1 <= len(palette) <= MAX_PALETTE
            or any(not isinstance(c, str) or not _COLOR.fullmatch(c) for c in palette)):
        raise ValueError("palette needs one to eight #RRGGBB colors")
    if (not isinstance(fills, list) or len(fills) > MAX_FILLS or not isinstance(strokes, list)
            or len(strokes) > MAX_STROKES or not (fills or strokes)):
        raise ValueError("empty drawing or invalid fill/stroke count")
    bounded_strokes = [_stroke_latex(line) for line in strokes]
    out: list[dict[str, str | float]] = []
    vertices = polygons = 0
    for fill in fills:
        if (not isinstance(fill, list) or not 2 <= len(fill) <= MAX_VERTICES // 3 + 1
                or type(fill[0]) is not int or not 0 <= fill[0] < len(palette)):
            raise ValueError("fill needs a palette index and an outer ring")
        rings = []
        for raw in fill[1:]:
            ring = _ring(raw)
            vertices += len(ring)
            if vertices > MAX_VERTICES:
                raise ValueError("drawing exceeds the vertex limit")
            rings.append(ring)
        _validate_rings(rings)
        pieces: dict[int, list[tuple[tuple[float, float], ...]]] = defaultdict(list)
        for poly in _pieces(rings):
            polygons += 1
            if polygons > MAX_POLYGONS:
                raise ValueError("drawing exceeds the compiled polygon limit")
            pieces[len(poly)].append(poly)
        for group in pieces.values():
            for start in range(0, len(group), 256):
                batch = group[start : start + 256]
                args = ",".join(map(_point, batch[0])) if len(batch) == 1 else ",".join(
                    "[" + ",".join(map(_point, col)) + "]" for col in zip(*batch, strict=True)
                )
                out.append({"latex": rf"\operatorname{{polygon}}\left({args}\right)", "color": palette[fill[0]],
                            "fillOpacity": 1, "lineOpacity": 1, "lineWidth": 0.5})
    out.extend({"latex": latex, "color": "#000000", "lineWidth": 1.5} for latex in bounded_strokes)
    return out
