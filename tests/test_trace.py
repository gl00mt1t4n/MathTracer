import cv2
import numpy as np

from desmos_tracer.lang import Canvas, Program
from desmos_tracer.trace import TOL, fit, trace


def drawing() -> np.ndarray:
    """A 384x288 sketch: a circle, a slanted stroke and a filled dark box, black on white."""
    img = np.full((288, 384, 3), 255, np.uint8)
    cv2.circle(img, (120, 140), 70, (0, 0, 0), 2)
    cv2.line(img, (230, 40), (360, 250), (0, 0, 0), 2)
    cv2.rectangle(img, (250, 180), (320, 260), (0, 0, 0), -1)
    return img


def near(a: np.ndarray, b: np.ndarray, px: int) -> np.ndarray:
    """For each pixel of a: is a pixel of b within px (chessboard distance)?"""
    grown = cv2.dilate(b.astype(np.uint8), np.ones((2 * px + 1,) * 2, np.uint8)).astype(bool)
    return grown[a]


def test_the_trace_redraws_every_edge_and_nothing_else():
    img = drawing()
    program = trace(img)
    assert program.invalid == 0
    ink = program.render()
    edges = cv2.Canny(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), 50, 150).astype(bool)
    assert near(ink, edges, 3).mean() > 0.97  # drawn curves sit on the sketch's edges
    assert near(edges, ink, 3).mean() > 0.95  # and cover them


def test_every_fitted_curve_stays_within_tolerance_of_its_path():
    t = np.linspace(0, 2 * np.pi, 400)
    circle = np.unique(np.c_[192 + 80 * np.cos(t), 144 + 80 * np.sin(t)].round().astype(int), axis=0)
    path = circle[np.argsort(np.arctan2(circle[:, 1] - 144, circle[:, 0] - 192))]  # ordered around the circle
    lines = fit(path)
    assert len(lines) > 1  # a closed loop is no single function of x or y
    ink = Program.parse("\n".join(lines), Canvas(384, 288)).render()
    on_path = np.zeros_like(ink)
    on_path[288 - 1 - path[:, 1], path[:, 0]] = True
    assert near(ink, on_path, int(np.ceil(TOL)) + 1).all()
