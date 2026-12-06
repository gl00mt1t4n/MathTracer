import numpy as np

from mathtracer.fills import rectangles


def test_adjacent_colors_tile_the_image_and_preserve_a_hole():
    labels = np.zeros((7, 9), dtype=np.uint8)
    labels[:, 6:] = 1
    labels[1:6, 1:6] = 2
    labels[2:5, 2:5] = 0
    painted = np.full_like(labels, 255)
    for color, rects in rectangles(labels).items():
        for left, top, right, bottom in rects:
            pixels = painted[top:bottom, left:right]
            assert (pixels == 255).all()
            pixels[:] = color
    np.testing.assert_array_equal(painted, labels)
