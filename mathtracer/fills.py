"""Palette fills tiling the source pixel cells, without tracing each boundary twice."""

from collections import defaultdict
from itertools import pairwise

import cv2
import numpy as np


def quantize(bgr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    lab = cv2.cvtColor(cv2.medianBlur(bgr, 5), cv2.COLOR_BGR2LAB)
    pixels = lab.reshape(-1, 3)
    k = min(8, len(np.unique(pixels, axis=0)))
    cv2.setRNGSeed(42)
    stop = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_MAX_ITER, 30, 0.2)
    _, labels, centers = cv2.kmeans(pixels.astype(np.float32), k, None, stop, 1, cv2.KMEANS_PP_CENTERS)
    palette = cv2.cvtColor(centers.round().astype(np.uint8)[None], cv2.COLOR_LAB2BGR)[0]
    return labels.reshape(bgr.shape[:2]), palette


def rectangles(labels: np.ndarray) -> dict[int, list[tuple[int, int, int, int]]]:
    """Per-color (left, top, right, bottom) pixel bounds; right and bottom are exclusive."""
    groups = defaultdict(list)
    active = {}
    for y, row in enumerate(labels):
        cuts = [0, *(np.flatnonzero(row[1:] != row[:-1]) + 1).tolist(), len(row)]
        runs = {(int(row[x]), x, right): active.pop((int(row[x]), x, right), y) for x, right in pairwise(cuts)}
        for (color, x, right), top in active.items():
            groups[color].append((x, top, right, y))
        active = runs
    for (color, x, right), top in active.items():
        groups[color].append((x, top, right, len(labels)))
    return groups


def expressions(labels: np.ndarray, palette: np.ndarray) -> list[dict[str, str | int]]:
    """Emit lists of rectangles so each palette color needs only a few Desmos expressions."""
    height = len(labels)
    out = []
    for color, rects in rectangles(labels).items():
        rgb = '#' + ''.join(f'{v:02x}' for v in palette[color, ::-1])
        for start in range(0, len(rects), 1000):
            corners = [[], [], [], []]
            for left, top, right, bottom in rects[start : start + 1000]:
                # Cover Desmos's antialias seams without extending as far as the next pixel center.
                x0, x1 = left - 0.25, right + 0.25
                y0, y1 = height - bottom - 0.25, height - top + 0.25
                points = ((x0, y0), (x1, y0), (x1, y1), (x0, y1))
                for group, (x, y) in zip(corners, points, strict=True):
                    group.append(f'({x},{y})')
            args = ','.join('[' + ','.join(group) + ']' for group in corners)
            out.append({"latex": rf"\operatorname{{polygon}}\left({args}\right)", "color": rgb, "fillOpacity": 1, "lineOpacity": 0})
    return out
