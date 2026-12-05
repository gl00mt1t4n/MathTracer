import cv2
import numpy as np
from conftest import face_frame

from mathtracer import search
from mathtracer.lang import Program
from mathtracer.score import Fidelity, fidelity, reward, target


def test_dark_interior_edges_draw_without_hatching():
    frame = np.full((384, 384, 3), 255, np.uint8)
    frame[40:344, 40:344] = 0
    frame[100:105, 110:270] = 75
    t = target(frame)
    assert (t.dark & t.detail)[96:109, 110:270].any()

    for program in (search.budget(t, 384), search.reference(t)):
        ink = program.render()
        assert ink[96:109, 110:270].any()
        assert not ink[150:300, 100:280].any()


def test_dense_contours_obey_tiny_and_default_caps():
    frame = np.full((384, 384, 3), 255, np.uint8)
    for r in range(14, 375, 18):
        for c in range(14, 375, 18):
            cv2.circle(frame, (c, r), 5, (0, 0, 0), -1)
    t = target(frame)
    assert search.reference(t).lines > 384
    assert search.budget(t, 0).text() == ""

    for cap, program in ((3, search.budget(t, 3)), (384, search.budget(t, 384))):
        assert program.lines == cap
        assert Program.parse(program.text(), t.canvas) == program
        assert reward(program.text(), t, cap, finished=True) > 0
        assert reward(program.text(), t, cap - 1, finished=True) == 0


def test_saved_teacher_beats_blank_and_dark_area_hatching(tmp_path):
    t = target(face_frame())
    budget = 384
    teacher = search.budget(t, budget).text()
    saved = tmp_path / "completion.txt"
    saved.write_text(teacher, encoding="utf-8")
    clean = fidelity(saved.read_text(encoding="utf-8"), t, budget)
    assert clean.valid and not clean.over_budget
    assert min(clean.precision, clean.outline_recall, clean.detail_recall, clean.fidelity) > 0.7

    blank = fidelity(" \n", t, budget)
    assert blank == Fidelity(valid=False, over_budget=False)

    hatch = "y 10 100 100 100"  # deep in the dark background, away from any contour
    hatch_only = fidelity(hatch, t, budget)
    assert hatch_only == Fidelity(valid=True, over_budget=False)
    dirty = fidelity(f"{teacher}\n{hatch}", t, budget)
    assert dirty.precision < clean.precision
    assert dirty.fidelity < clean.fidelity
    assert dirty.outline_recall == clean.outline_recall
    assert dirty.detail_recall == clean.detail_recall


def test_malformed_and_oversized_completions_earn_no_quality(face):
    line = "ellipse 192 100 68 83"
    assert fidelity(line, face, 1).fidelity > 0
    assert fidelity(f"{line}\nnot an equation", face, 2) == Fidelity(False, False)
    assert fidelity(f"{line}\nnot an equation", face, 1) == Fidelity(False, True)
    assert fidelity(f"{line}\ny 0 0 {'9' * 5000} 0", face, 2) == Fidelity(False, False)
    budget = 384
    assert fidelity((line + "\n") * (budget + 1), face, budget) == Fidelity(True, True)


def test_valid_equation_that_draws_no_pixels_earns_no_quality(face):
    text = f"y 0 {face.canvas.height} {face.canvas.width} {face.canvas.height}"
    assert fidelity(text, face, 1) == Fidelity(True, False)
