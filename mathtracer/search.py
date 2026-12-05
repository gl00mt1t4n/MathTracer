"""Drawings with at most k equations: which curves to keep when the budget binds.

- `greedy(t, k)`: candidates are curves fitted to every traced line at two tolerances, upright ellipses on target
  lines, and hatching rows across dark areas; a lazy greedy loop adds the candidate that raises `score.score` most.
  Every prefix is the answer at that budget, so the order is an importance order.
- `budget(t, k)`: per traced path, a frontier of cheaper and finer fits (polygon simplifications, curve fits,
  an ellipse); each path gets its cheapest fit, then leftover equations buy the best fidelity per equation.
  Returns the uncapped trace when it already fits.

Origin: MathTrace's `search.py` and `contour.py` (halo-mathtrace `15c9c920`).
"""

import heapq
from itertools import pairwise

import cv2
import numpy as np

from mathtracer.lang import Curve, Program, parse_line
from mathtracer.score import FAR, SPACING, Target, cells, combine, credit, near, score
from mathtracer.trace import TOL, fit

TOLS = (TOL, 3.0)  # greedy candidates: max px a fitted curve may stray from its traced path, fine and coarse
ELLIPSE_MIN_PX = 12  # traced paths this long also try an ellipse
ELLIPSE_TILT_DEG = 12  # the fitted ellipse must be this close to upright: the language has no rotation
ELLIPSE_FIT_PX = 1.5  # mean px the path may stray from that ellipse
ELLIPSE_ON_LINES = 0.7  # mean line credit a greedy ellipse must earn: most of it lies on target lines
SIMPLIFY_TOLS = (8.0, 4.0, 2.25, 1.15, 0.65)  # budget frontier: polygon simplification tolerances, coarse to fine
Fit = tuple[float, tuple[Curve, ...]]


def ellipse(path: np.ndarray) -> str | None:
    """The ellipse fitted to the path, if it is within ELLIPSE_TILT_DEG of upright and the path keeps within
    ELLIPSE_FIT_PX of it on average."""
    mid = path.mean(0)
    x, y = (path - mid).T
    a, b, c, d, e = np.linalg.lstsq(np.c_[x * x, x * y, y * y, x, y], np.ones(len(x)), rcond=None)[0]
    m = np.array([[a, b / 2], [b / 2, c]])  # the conic is p.m.p + (d, e).p = 1
    lam, vec = np.linalg.eigh(m)
    if lam[0] <= 0:
        return None
    centre = -np.linalg.solve(m, (d, e)) / 2
    g = 1 + centre @ m @ centre  # (p - centre).m.(p - centre) = g
    tilt = np.degrees(np.arctan2(abs(vec[1, 0]), abs(vec[0, 0])))  # of the first axis from the x axis
    if min(tilt, 90 - tilt) >= ELLIPSE_TILT_DEG:
        return None
    (x, y), (rx, ry) = mid + centre, np.sqrt(g / lam)[:: 1 if tilt < 45 else -1]
    off = np.abs(np.hypot((path[:, 0] - x) / rx, (path[:, 1] - y) / ry) - 1) * min(rx, ry)
    return (
        f"ellipse {round(x)} {round(y)} {max(1, round(rx))} {max(1, round(ry))}"
        if off.mean() < ELLIPSE_FIT_PX
        else None
    )


def propose(t: Target) -> list[Curve]:
    """Greedy candidates: curves fitted to every traced target line at each tolerance, ellipses that lie on target
    lines, and hatching rows across dark areas."""
    canvas, h = t.canvas, t.dark.shape[0]
    lines = []
    for a, b in pairwise(t.bounds):
        path = t.paths[a:b]
        lines += [line for tol in TOLS for line in fit(path, tol)]
        if len(path) >= ELLIPSE_MIN_PX and (e := ellipse(path)) and (curve := parse_line(e, canvas)):
            on = t.near_line.ravel()[Program(canvas, (curve,)).inks()[0]]
            lines += [e] if on.mean() >= ELLIPSE_ON_LINES else []
    for r in range(SPACING // 2, h, SPACING):
        edges = np.flatnonzero(np.diff(np.r_[0, t.dark[r], 0]))
        y = h - 1 - r
        lines += [f"y {a} {y} {b - 1} {y}" for a, b in zip(edges[::2], edges[1::2], strict=True) if b - a >= SPACING]
    return [curve for line in dict.fromkeys(lines) if (curve := parse_line(line, canvas))]


def greedy(t: Target, k: int) -> Program:
    """Up to k lines in importance order: lazy greedy, each line the candidate that raises the score most."""
    canvas, (h, w) = t.canvas, t.dark.shape
    cands = propose(t)
    inks = Program(canvas, tuple(cands)).inks()
    dark = t.dark.ravel()
    cell, area = cells(h, w)
    lines = np.full((h, w), -1)
    lines.ravel()[t.lines] = np.arange(len(t.lines))  # each target line pixel's place in t.recall
    r = int(FAR)

    def cover(ink: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Target line pixels within FAR of a line's light-area ink, and the credit it gives each."""
        y, x = np.divmod(ink[~dark[ink]], w)
        if not len(y):
            return np.empty(0, int), np.empty(0)
        y0, x0 = max(y.min() - r, 0), max(x.min() - r, 0)
        window = lines[y0 : y.max() + r + 1, x0 : x.max() + r + 1]
        mask = np.zeros(window.shape, bool)
        mask[y - y0, x - x0] = True
        at = np.flatnonzero(window >= 0)
        return window.ravel()[at], credit(near(mask, at))

    precision = [np.maximum(t.near_line.ravel()[ink], dark[ink]).mean() for ink in inks]
    covers = [cover(ink) for ink in inks]
    # The drawing so far, as the running sums its score is made of.
    drawn, count, got = np.zeros(dark.size, bool), np.zeros(len(area)), np.zeros(len(t.lines))
    recall, total, n, best = np.zeros(2), 0.0, 0, score([], t)[0]

    def rise(i: int) -> np.ndarray:
        idx, c = covers[i]
        return t.recall[:, idx] @ np.maximum(c - got[idx], 0)

    def gain(i: int) -> float:
        new = inks[i][~drawn[inks[i]]]
        darkness = (count + np.bincount(cell[new], minlength=len(area))) / area
        return combine(darkness, (total + precision[i]) / (n + 1), recall + rise(i), t)[0] - best

    heap = [(-gain(i), i) for i in range(len(cands))]
    heapq.heapify(heap)
    chosen = []
    while heap and len(chosen) < k:
        _, i = heapq.heappop(heap)
        g = gain(i)
        if heap and g < -heap[0][0]:  # a stale bound: requeue at its current gain
            heapq.heappush(heap, (-g, i))
        elif g > 0:
            new = inks[i][~drawn[inks[i]]]
            drawn[new] = True
            count += np.bincount(cell[new], minlength=len(area))
            recall += rise(i)
            idx, c = covers[i]
            got[idx] = np.maximum(got[idx], c)
            total, n, best = total + precision[i], n + 1, best + g
            chosen.append(cands[i])
    return Program(canvas, tuple(chosen))


def reference(t: Target) -> Program:
    """Uncapped: every traced path fitted at the finest tolerance (the same curves `trace.trace` draws)."""
    lines = dict.fromkeys(line for a, b in pairwise(t.bounds) for line in fit(t.paths[a:b], TOL))
    return Program.parse("\n".join(lines), t.canvas)


def _frontier(t: Target, path: np.ndarray, k: int) -> list[Fit]:
    """The path's fits from cheapest to finest, each worth more than every cheaper one: (value, curves)."""
    canvas = t.canvas
    x, y = path.T
    r = canvas.height - 1 - y
    weight = (0.7 + 1.6 * t.outline[r, x].mean()) * len(path) ** 0.92
    closed = len(path) >= 6 and np.linalg.norm(path[0] - path[-1]) <= 1.5
    points = path.astype(np.int32)[:, None, :]
    variants = []
    for tol in SIMPLIFY_TOLS:
        simple = cv2.approxPolyDP(points, tol, closed)[:, 0, :]
        if closed and len(simple) >= 3:
            simple = np.vstack((simple, simple[0]))
        if len(simple) < 2:
            simple = path[[0, len(path) // 2]]
        variants.append(
            tuple(line for a, b in pairwise(simple) if (a != b).any() for line in fit(np.array([a, b]), tol))
        )
        variants.append(tuple(fit(path, tol)))
    if closed and (e := ellipse(path)):
        variants.append((e,))

    choices: dict[int, Fit] = {}
    for text in dict.fromkeys(variants):
        if not 0 < len(text) <= k:
            continue
        program = Program.parse("\n".join(text), canvas)
        if program.invalid:
            continue
        ink = np.unique(np.concatenate(program.inks()))
        if not len(ink):
            continue
        iy, ix = np.divmod(ink, canvas.width)
        # Compare the rasterized fit and source path in their joint bounding box.
        top, left = min(r.min(), iy.min()), min(x.min(), ix.min())
        shape = max(r.max(), iy.max()) - top + 1, max(x.max(), ix.max()) - left + 1
        source, drawn = (r - top, x - left), (iy - top, ix - left)
        mask = np.ones(shape, np.uint8)
        mask[drawn] = 0
        dist = cv2.distanceTransform(mask, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)[source]
        recall = np.maximum(0, 1 - dist / 3).mean()
        mask.fill(1)
        mask[source] = 0
        off = cv2.distanceTransform(mask, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)[drawn]
        precision = np.maximum(0, 1 - off / 3).mean()
        value = weight * precision * recall
        if value > choices.get(program.lines, (0.0, ()))[0]:
            choices[program.lines] = value, program.curves

    frontier: list[Fit] = [(0.0, ())]
    for _, choice in sorted(choices.items()):
        if choice[0] > frontier[-1][0]:
            frontier.append(choice)
    return frontier


def budget(t: Target, k: int) -> Program:
    """Give each path a cheap fit when possible, then spend remaining equations on fidelity."""
    if k <= 0:
        return Program(t.canvas, ())
    tight = reference(t)
    if tight.lines <= k:
        return tight
    options = [frontier for a, b in pairwise(t.bounds) if len(frontier := _frontier(t, t.paths[a:b], k)) > 1]
    picked = [0] * len(options)
    room = k
    for i in sorted(range(len(options)), key=lambda i: options[i][1][0] / len(options[i][1][1]), reverse=True):
        cost = len(options[i][1][1])
        if cost <= room:
            picked[i] = 1
            room -= cost

    while room:
        best = (0.0, -1, 0, 0)
        for i, fits in enumerate(options):
            value, curves = fits[picked[i]]
            for j in range(picked[i] + 1, len(fits)):
                improved, candidate = fits[j]
                cost = len(candidate) - len(curves)
                if cost > room:
                    break
                best = max(best, ((improved - value) / cost, i, j, cost))
        _, i, j, cost = best
        if i == -1:
            break
        picked[i] = j
        room -= cost
    return Program(t.canvas, tuple(c for fits, i in zip(options, picked, strict=True) for c in fits[i][1]))
