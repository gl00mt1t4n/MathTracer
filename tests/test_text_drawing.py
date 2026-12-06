import json
import re
from itertools import pairwise

import numpy as np
import pytest

from mathtracer.lang import desmos
from training.drawing import CANVAS_SIZE, MAX_STROKES, compile_drawing
from training.labels import label_from_palette, trace_label

PALETTE = ["#ffeedd", "#008800", "#cc0000", "#1111aa"]
POINT = re.compile(r"\((-?[0-9.]+),(-?[0-9.]+)\)")


def rectangle(x, y, w, h):
    return [x, y, x + w, y, x + w, y + h, x, y + h]


def drawing(*fills, strokes=()):
    return {"palette": PALETTE, "fills": list(fills), "strokes": list(strokes)}


def polygons(expressions):
    for item in expressions:
        latex = item["latex"]
        if not latex.startswith(r"\operatorname{polygon}"):
            continue
        args = re.findall(r"\[([^]]+)\]", latex)
        cols = [[tuple(map(float, p)) for p in POINT.findall(arg)] for arg in args or [latex]]
        for points in zip(*cols, strict=True) if args else cols:
            yield item["color"], points


def inside(x, y, points):
    return sum(
        (b > y) != (d > y) and x < a + (c - a) * (y - b) / (d - b)
        for (a, b), (c, d) in pairwise([*points, points[0]])
    ) % 2


def top_color(x, y, shapes):
    return next((c for c, points in reversed(shapes) if inside(x, y, points)), None)


def test_ordered_fills_expose_lower_colors_through_holes_and_strokes_paint_last():
    stroke = "y 4 4 12 9"
    record = drawing(
        [0, rectangle(0, 0, 24, 24)],
        [1, rectangle(4, 4, 16, 16), [8, 8, 16, 9, 12, 16]],
        [2, rectangle(13, 7, 9, 9)],
        strokes=[stroke, "ellipse 14 14 3 2"],
    )
    expressions = compile_drawing(json.loads(json.dumps(record)))
    shapes = list(polygons(expressions))
    assert [e["latex"] for e in expressions[-2:]] == [desmos(s) for s in record["strokes"]]
    assert top_color(2.5, 2.5, shapes) == PALETTE[0]
    assert top_color(7.5, 10.5, shapes) == PALETTE[1]
    assert top_color(11.5, 10.5, shapes) == PALETTE[0]  # lower color, not a white patch
    assert top_color(13.5, 10.5, shapes) == PALETTE[2]  # overpaints both through and beside the hole
    assert top_color(21.5, 10.5, shapes) == PALETTE[2]
    assert top_color(26.5, 10.5, shapes) is None
    assert all(len(p) >= 3 and len(set(p)) == len(p) for _, p in shapes)


def test_palette_contours_match_every_pixel_of_touching_regions_and_pinches():
    labels = np.zeros((11, 13), dtype=np.uint8)
    labels[:, 8:] = 1
    labels[1:9, 1:8] = 2
    labels[3:7, 3:6] = 0
    labels[2, 2] = 0  # diagonal contact between two holes
    labels[4, 4] = 3
    labels[8, 7] = 1  # a third color cuts the shared boundary
    record = label_from_palette(labels, PALETTE)
    assert sum(len(ring) // 2 for _, *rings in record["fills"] for ring in rings) < 64
    shapes = list(polygons(compile_drawing(record)))
    h, w = labels.shape
    dx, dy = (CANVAS_SIZE - w) // 2, (CANVAS_SIZE - h) // 2
    # Probe interiors on both sides of each original cell, not just centers.
    for r, c in np.ndindex(labels.shape):
        for offset in (0.01, 0.99):
            assert top_color(dx + c + offset, dy + h - r - offset, shapes) == PALETTE[labels[r, c]]


def test_trace_label_exports_editable_regions_from_bgr():
    image = np.full((64, 128, 3), 255, dtype=np.uint8)
    image[10:60, :64] = (0, 0, 200)
    image[20:40, 16:48] = 255
    image[10:60, 64:] = (0, 180, 0)
    record = trace_label(image)
    shapes = list(polygons(compile_drawing(record)))
    left, hole, right = (top_color(x, 65.5, shapes) for x in (8.5, 30.5, 108.5))
    r, g, b = bytes.fromhex(left[1:])
    assert r > max(b, g) + 100
    assert hole == "#ffffff"
    r, g, b = bytes.fromhex(right[1:])
    assert g > max(r, b) + 100
    assert top_color(8.5, 4.5, shapes) is None


@pytest.mark.parametrize(
    "record",
    [
        drawing(),
        drawing([4, rectangle(0, 0, 20, 20)]),
        drawing([0, rectangle(0, 0, CANVAS_SIZE + 1, 4)]),
        drawing([0, [0, 0, 1, 2, float("nan"), 0]]),
        drawing([0, [0, 0, float("inf"), 2, 1, 0]]),
        drawing([0, [0, 0, True, 2, 1, 0]]),
        drawing([0, [0, 0, 8, 8, 0, 8, 9, 0]]),  # self-crossing with nonzero signed area
        drawing([0, rectangle(0, 0, 20, 20), rectangle(18, 18, 7, 7)]),
        drawing([0, rectangle(0, 0, 20, 20), rectangle(24, 24, 7, 7)]),
        drawing([0, rectangle(0, 0, 20, 20), rectangle(2, 2, 10, 10), rectangle(4, 4, 2, 2)]),
        drawing(strokes=["y 1 2 200 3"]),
        drawing(strokes=["ellipse 1 8 2 2"]),
        drawing(strokes=["y 1 0 2 0 3 20"]),  # in-bounds nodes, out-of-bounds interpolation
        drawing(strokes=["y 0 0 1 1"] * (MAX_STROKES + 1)),
        drawing(strokes=["image https://example.org/a.png"]),
        {"palette": ["red"], "fills": [], "strokes": ["y 0 0 1 1"]},
        {**drawing(strokes=["x 0 0 1 1"]), "image": "https://example.org/a.png"},
    ],
)
def test_invalid_geometry_is_rejected_as_data(record):
    with pytest.raises(ValueError):
        compile_drawing(record)
