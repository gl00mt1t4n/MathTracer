"""Image to Desmos equations, deterministic and uncapped. No model, no reward, no search: plain geometry.

1. Shrink the image so its long side is `long_side` px; every pixel becomes a unit square of the graph, y up.
2. Find the lines a person would ink:
   - dark areas (one Otsu threshold) and the 1 px outline on the light side of their edges;
   - ink strokes: pixels darker than their neighbourhood, thinned to 1 px centre lines;
   - extra edges from Canny edge detection, kept when long or backed by a coarser edge map.
3. Walk those 1 px lines into ordered paths, cut at junctions.
4. Fit each path with the fewest bounded curves: y = polynomial of x (or x = polynomial of y) through 2 to 4 of its
   points, within TOL px of every path pixel; a path that no single curve fits is split in half and fitted again.

Every curve is one Desmos equation with a domain restriction, so the output pastes straight into Desmos.
Origin: MathTrace's `contour.reference` (halo-mathtrace `15c9c920`), kept here whole on the user's instruction.
Budgeted drawings (at most k equations) live in `search.py`, scored by `score.py`; this module never caps.
"""

import cv2
import numpy as np

from mathtracer.lang import CURVE_POINTS, Canvas, Program

LONG_SIDE = 384  # px of the image's longer side, and of the graph
TOL = 1.2  # max px a fitted curve may stray from its traced path
BARS = 24  # brightest value a letterbox or pillarbox bar may show
BLUR = 3  # Gaussian kernel before the dark/light threshold
CLEAN = 3  # open+close kernel: drops 1-2 px specks and pinholes from the dark areas
INK_BLOCK, INK_OFFSET = 9, 12  # ink is a pixel darker than the mean of this window by this much
INK_OPEN = 2  # open kernel: drops 1 px ink noise
MIN_PX = 3  # traced lines shorter than this are noise
EDGE_LONG, EDGE_SHORT, EDGE_SUPPORT = 16, 8, 0.35  # Canny paths this long count; shorter ones need coarse support
STEPS = ((0, 1), (1, 0), (0, -1), (-1, 0), (1, 1), (1, -1), (-1, 1), (-1, -1))  # 4-neighbours first: walks hug lines


def crop_bars(bgr: np.ndarray) -> np.ndarray:
    """The image cut to the box outside letterbox and pillarbox bars."""
    lit = bgr.max(-1) > BARS
    rows, cols = np.flatnonzero(lit.any(1)), np.flatnonzero(lit.any(0))
    return bgr[rows[0] : rows[-1] + 1, cols[0] : cols[-1] + 1]


def _ring(img: np.ndarray) -> tuple[list[np.ndarray], np.ndarray]:
    """The 8 neighbours of every pixel clockwise from north, and the number of separate branches leaving it."""
    p = np.pad(img.astype(np.uint8), 1)
    n = [p[:-2, 1:-1], p[:-2, 2:], p[1:-1, 2:], p[2:, 2:], p[2:, 1:-1], p[2:, :-2], p[1:-1, :-2], p[:-2, :-2]]
    return n, sum((n[i] == 0) & (n[(i + 1) % 8] == 1) for i in range(8))


def thin(mask: np.ndarray) -> np.ndarray:
    """Zhang-Suen thinning to 1 px centre lines."""
    img = mask.astype(np.uint8)
    while True:
        changed = False
        for first in (True, False):
            n, a = _ring(img)
            side = (n[0] * n[2] * n[4], n[2] * n[4] * n[6]) if first else (n[0] * n[2] * n[6], n[0] * n[4] * n[6])
            kill = (img == 1) & (sum(n) >= 2) & (sum(n) <= 6) & (a == 1) & (side[0] == 0) & (side[1] == 0)
            if kill.any():
                img[kill], changed = 0, True
        if not changed:
            return img.astype(bool)


def _next(p: tuple[int, int], left: set[tuple[int, int]]) -> list[tuple[int, int]]:
    return [q for q in ((p[0] + dr, p[1] + dc) for dr, dc in STEPS) if q in left]


def walk(skel: np.ndarray) -> list[np.ndarray]:
    """Ordered pixel paths (x, y up) of a 1 px skeleton, cut at junctions; paths shorter than MIN_PX dropped."""
    h = skel.shape[0]
    core = skel & (_ring(skel)[1] <= 2)
    _, lab = cv2.connectedComponents(core.view(np.uint8), connectivity=8)
    rc, ids = np.argwhere(core), lab[core]
    order = np.argsort(ids, kind="stable")
    out = []
    for comp in np.split(rc[order], np.flatnonzero(np.diff(ids[order])) + 1):
        left = set(map(tuple, comp.tolist()))
        while left:  # one walk per branch, from an end when there is one, until every pixel is used
            path = [min([p for p in left if len(_next(p, left)) <= 1] or left)]
            left.discard(path[0])
            while nxt := _next(path[-1], left):
                path.append(nxt[0])
                left.discard(nxt[0])
            if len(path) >= MIN_PX:
                out.append(np.array([(c, h - 1 - r) for r, c in path]))
    return out


def _dilate(mask: np.ndarray, radius: int) -> np.ndarray:
    return cv2.dilate(mask.view(np.uint8), np.ones((2 * radius + 1,) * 2, np.uint8)).astype(bool)


def layers(bgr: np.ndarray, long_side: int = LONG_SIDE, edges: bool = True) -> tuple[np.ndarray, ...]:
    """(dark, outline, detail) masks at `long_side` px on the longer side: dark areas, the 1 px outline on their light
    side, and 1 px detail lines. `edges` adds supported Canny edges to detail, inside dark areas too."""
    h, w = bgr.shape[:2]
    scale = long_side / max(h, w)
    size = (round(w * scale), round(h * scale))
    gray = cv2.resize(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), size, interpolation=cv2.INTER_AREA)
    _, light = cv2.threshold(cv2.GaussianBlur(gray, (BLUR,) * 2, 0), 0, 1, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    clean = np.ones((CLEAN,) * 2, np.uint8)
    dark = cv2.morphologyEx(cv2.morphologyEx(light, cv2.MORPH_OPEN, clean), cv2.MORPH_CLOSE, clean) == 0
    ink = cv2.adaptiveThreshold(gray, 1, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, INK_BLOCK, INK_OFFSET)
    ink = cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((INK_OPEN,) * 2, np.uint8)).astype(bool)
    outline = ~dark & _dilate(dark, 1)
    detail = thin(ink & ~dark) & ~outline
    _, feature, stats, _ = cv2.connectedComponentsWithStats(detail.view(np.uint8), connectivity=8)
    keep = stats[:, cv2.CC_STAT_AREA] >= MIN_PX
    keep[0] = False  # the background
    detail &= keep[feature]
    outline = thin(outline)
    if not edges:
        return dark, outline, detail

    # Edges the stencil misses, inside dark areas too: fine Canny paths, kept when long or backed by coarse edges.
    lum = cv2.cvtColor(cv2.resize(bgr, size, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2LAB)[:, :, 0]
    fine = cv2.Canny(cv2.GaussianBlur(lum, (3, 3), 0.65), 26, 66).astype(bool)
    supported = _dilate(cv2.Canny(cv2.GaussianBlur(lum, (5, 5), 1.2), 24, 58).astype(bool), 2)
    for path in walk(fine & ~_dilate(outline | detail, 1)):
        x, y = path.T
        r = fine.shape[0] - 1 - y
        if len(path) >= EDGE_LONG or (len(path) >= EDGE_SHORT and supported[r, x].mean() >= EDGE_SUPPORT):
            detail[r, x] = True
    return dark, outline, detail


def fit(path: np.ndarray, tol: float = TOL) -> list[str]:
    """Polynomial curves through 2 to 4 points of the path, split until each stays within tol px of it."""
    for kind, a in (("y", 0), ("x", 1)):
        p = path if path[-1, a] >= path[0, a] else path[::-1]
        if not (np.diff(p[:, a]) >= 0).all():
            continue
        for k in range(CURVE_POINTS[0], CURVE_POINTS[1] + 1):
            pts = p[np.linspace(0, len(p) - 1, k).round().astype(int)]
            if (np.diff(pts[:, a]) > 0).all():
                c = np.polyfit(pts[:, a], pts[:, 1 - a], k - 1)
                if np.abs(np.polyval(c, p[:, a]) - p[:, 1 - a]).max() <= tol:
                    return [f"{kind} " + " ".join(map(str, pts.ravel().tolist()))]
    m = len(path) // 2
    return fit(path[: m + 1], tol) + fit(path[m:], tol)


def trace(bgr: np.ndarray, long_side: int = LONG_SIDE, tol: float = TOL) -> Program:
    """Every traced line of the image (bars already cropped) as curves, duplicates dropped."""
    _, outline, detail = layers(bgr, long_side)
    mask = outline | detail
    canvas = Canvas(mask.shape[1], mask.shape[0])
    curves = dict.fromkeys(line for path in walk(mask) for line in fit(path, tol))
    return Program.parse("\n".join(curves), canvas)
