"""How well a drawing matches an image: the target the image asks for, and two scores of a drawing against it.

- `score`: the search's objective. Tone (hatching darkness on 8 px cells) plus soft outline and detail F-scores.
  It rewards covering dark areas, so a drawing that is mostly hatching rows can score 0.9 while reading poorly.
- `fidelity`: contour-only. Precision and recall of the drawn lines against the target lines, no tone credit.

Origin: MathTrace's `reward.py`, `image.targets`, `contour.target` and `contour_eval.py` (halo-mathtrace `15c9c920`).
"""

from dataclasses import dataclass
from functools import cache

import cv2
import numpy as np

from mathtracer.lang import Canvas, Program
from mathtracer.trace import LONG_SIDE, MIN_PX, layers, walk

SPACING = 6  # hatch spacing: a line every SPACING px reads as fully dark
NEAR, FAR = 1.5, 6.0  # a drawn line within NEAR px of a target line gets full credit, beyond FAR none
CELL = 8  # tone is compared on CELL x CELL blocks
WEIGHTS = (0.3, 0.3, 0.4)  # tone, outline, detail
FEATURE_PX = 40  # a detail feature (connected ink line) counts with weight min(size, FEATURE_PX)


@dataclass(frozen=True, slots=True)
class Target:
    """An image's drawing target as plain arrays: np.savez(path, **asdict(t)) saves it, Target(**np.load(path)) loads it."""

    dark: np.ndarray  # (h, w) bool: dark areas, which hatching shades
    outline: np.ndarray  # (h, w) bool: 1 px lines on the light side of dark-area edges
    detail: np.ndarray  # (h, w) bool: 1 px detail lines
    near_line: np.ndarray  # (h, w) float: credit an ink pixel here earns by its distance to the nearest target line
    shade: np.ndarray  # (cells,) float: how dark each tone cell should read
    recall: np.ndarray  # (2, line pixels) float: weight of each line pixel in outline and detail recall
    paths: np.ndarray  # (points, 2) int: traced target lines in canvas coordinates, concatenated
    bounds: np.ndarray  # (paths + 1,) int: path i is paths[bounds[i] : bounds[i + 1]]

    @property
    def canvas(self) -> Canvas:
        return Canvas(self.dark.shape[1], self.dark.shape[0])

    @property
    def lines(self) -> np.ndarray:
        """Flat indices of the target line pixels, in the order `recall` weighs them."""
        return np.flatnonzero(self.outline | self.detail)


def target(bgr: np.ndarray, long_side: int = LONG_SIDE, edges: bool = True) -> Target:
    """The image's target. `edges` adds supported Canny edges (the uncapped tracer's lines, `contour.target`);
    without it the target is the plain stencil the greedy search was built on (`image.targets`)."""
    dark, outline, detail = layers(bgr, long_side, edges)
    lines = outline | detail
    at = np.flatnonzero(lines)
    _, feature, stats, _ = cv2.connectedComponentsWithStats(detail.view(np.uint8), connectivity=8)
    size = stats[:, cv2.CC_STAT_AREA]
    if edges:  # each detail feature weighs the square root of its capped size
        weight = np.sqrt(np.minimum(size, FEATURE_PX))
    else:  # each detail feature weighs its capped size
        weight = np.where(size >= MIN_PX, np.minimum(size, FEATURE_PX), 0)
    weight[0] = 0  # the background
    per_px = weight / np.maximum(size, 1)
    paths = walk(lines)
    return Target(
        dark=dark,
        outline=outline,
        detail=detail,
        near_line=credit(near(lines, np.arange(lines.size))).reshape(lines.shape),
        shade=np.minimum(1, pool(dark) + SPACING * pool(lines)),
        recall=np.stack(
            [outline.ravel()[at] / max(outline.sum(), 1), per_px[feature.ravel()[at]] / max(weight.sum(), 1)]
        ),
        paths=np.concatenate([np.empty((0, 2), int), *paths]),
        bounds=np.cumsum([0, *map(len, paths)]),
    )


def near(ink: np.ndarray, at: np.ndarray) -> np.ndarray:
    """Euclidean distance from each pixel `at` (flat index) to the nearest ink pixel, exact up to FAR and capped there."""
    h, w = ink.shape
    r = int(FAR)
    col = np.arange(w)
    # Distance along the row to the nearest ink, from the last ink column at or left of each pixel and the first at
    # or right of it; capped past r, where it can no longer bring a pixel within FAR.
    left = np.maximum.accumulate(np.where(ink, col, -2 * w), 1)
    right = np.minimum.accumulate(np.where(ink, col, 3 * w)[:, ::-1], 1)[:, ::-1]
    across = np.minimum(np.minimum(col - left, right - col), r + 1) ** 2
    across = np.pad(across, ((r, r), (0, 0)), constant_values=(r + 1) ** 2)  # rows off the canvas hold no ink
    y, x = np.divmod(at, w)
    dy = np.arange(-r, r + 1)[:, None]
    return np.minimum(np.sqrt((across[y + r + dy, x] + dy**2).min(0)), FAR)


def credit(d: np.ndarray) -> np.ndarray:
    """Full credit within NEAR px of a line, none beyond FAR, linear between."""
    return np.clip((FAR - d) / (FAR - NEAR), 0, 1)


@cache
def cells(h: int, w: int) -> tuple[np.ndarray, np.ndarray]:
    """Tone cell of every pixel (flat) and pixels per cell: CELL px squares, partial at the far edges."""
    row, col = np.divmod(np.arange(h * w), w)
    cell = row // CELL * -(-w // CELL) + col // CELL
    return cell, np.bincount(cell)


def pool(mask: np.ndarray) -> np.ndarray:
    """Share of each tone cell the mask covers."""
    cell, area = cells(*mask.shape)
    return np.bincount(cell, mask.ravel(), len(area)) / area


def f1(p: float, r: float) -> float:
    return 2 * p * r / (p + r) if p + r else 0.0


def combine(
    darkness: np.ndarray, precision: float, recall: np.ndarray, t: Target
) -> tuple[float, float, float, float]:
    """(total, tone, outline, detail) from the ink's share of each tone cell, mean line precision and both recalls."""
    tone = 1 - np.abs(np.minimum(1, SPACING * darkness) - t.shade).mean()
    parts = (tone, f1(precision, recall[0]), f1(precision, recall[1]))
    return float(np.dot(WEIGHTS, parts)), *map(float, parts)


def score(inks: list[np.ndarray], t: Target) -> tuple[float, float, float, float]:
    """(total, tone, outline, detail) of a drawing given as the pixels each line inks (Program.inks).

    tone: 1 - mean darkness error on CELL blocks; hatching every SPACING px reads as fully dark.
    outline, detail: soft F-scores of the ink on light areas against the edge lines and the interior detail lines.
    Recall credits a target line pixel by its distance to that ink (credit), and detail recall is averaged per
    feature (connected line), so an eye counts as much as its size, capped at FEATURE_PX.
    Precision is per line: a line is justified where it runs inside dark areas or near a target line.
    """
    inks = [i for i in inks if len(i)]
    drawn = np.zeros(t.dark.size, bool)
    precision = 0.0
    if inks:
        px = np.concatenate(inks)
        drawn[px] = True
        n = np.array([len(i) for i in inks])
        justified = np.maximum(t.near_line.ravel()[px], t.dark.ravel()[px])
        precision = (np.add.reduceat(justified, np.cumsum(n) - n) / n).mean()
    recall = t.recall @ credit(near((drawn & ~t.dark.ravel()).reshape(t.dark.shape), t.lines))
    return combine(pool(drawn.reshape(t.dark.shape)), precision, recall, t)


def reward(text: str, t: Target, k: int, *, finished: bool) -> float:
    """RL reward: `score` of the drawn program; 0 when the output was cut off or uses more than k lines."""
    program = Program.parse(text, t.canvas)
    if not finished or program.lines > k:
        return 0.0
    return score(program.inks(), t)[0]


@dataclass(frozen=True, slots=True)
class Fidelity:
    valid: bool  # at least one equation and no malformed lines; independent of the budget
    over_budget: bool
    precision: float = 0.0
    outline_recall: float = 0.0
    detail_recall: float = 0.0
    fidelity: float = 0.0


def fidelity(text: str, t: Target, budget: int) -> Fidelity:
    """Contour-only score: the union of drawn pixels against outline and detail lines, no tone credit."""
    if budget < 0:
        raise ValueError("equation budget must be nonnegative")
    try:
        program = Program.parse(text, t.canvas)
    except ValueError:
        # An overlong integer can exceed Python's conversion limit before the parser can reject it.
        return Fidelity(False, sum(bool(line.strip()) for line in text.splitlines()) > budget)
    valid = program.lines > 0 and not program.invalid
    over_budget = program.lines > budget
    if not valid or over_budget:
        return Fidelity(valid, over_budget)
    drawn = program.render()
    ink = np.flatnonzero(drawn)
    if not ink.size:
        return Fidelity(valid, over_budget)
    precision = float(t.near_line.ravel()[ink].mean())
    outline, detail = map(float, np.minimum(1, t.recall @ credit(near(drawn, t.lines))))
    parts = [f1(precision, r) for r, weights in zip((outline, detail), t.recall, strict=True) if weights.any()]
    return Fidelity(valid, over_budget, precision, outline, detail, sum(parts) / len(parts) if parts else 0.0)
