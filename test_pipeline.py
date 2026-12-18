"""Small deterministic regressions for geometry, split isolation and the scoring CLI."""

import tempfile
import unittest
from pathlib import Path

import cv2 as cv
import numpy as np

from align import pixel_locations, transform
from export_training import arrays
from metrics import ranking
from ranker import combine, weights, write
from surface import project
from transfer import raster


class TransferTests(unittest.TestCase):
    def test_patch_inversion(self):
        r, c = np.indices((9, 11))
        m = np.stack((20.0 * c + 11, 20.0 * r + 19, 100 + 0.75 * r * c), axis=2)
        p = pixel_locations(m, np.array([2, 6, 7]), np.array([4, 8, 9]))
        result = project(m, p[:, None, :])[:, 0]
        np.testing.assert_allclose(
            result[:, :2], [[1.8, 1], [3.4, 2.6], [3.8, 3]], atol=2e-4
        )
        self.assertLess(float(result[:, 2].max()), 1e-3)

    def test_mesh_hole(self):
        a = np.ones((3, 3, 3))
        a[1, 1] = -1
        self.assertTrue(np.all(pixel_locations(a, np.array([0]), np.array([0])) < 0))

    def test_transform_direction(self):
        m = [[2, 0, 0, 3], [0, 2, 0, 1], [0, 0, 2, 0]]
        got = transform(np.array([[4.0, 5.0, 6.0], [-1.0, 0, 2]]), m)
        np.testing.assert_array_equal(got, [[11, 11, 12], [-1, -1, -1]])

    def test_raster_never_fills_background(self):
        p = np.array([[0.0, 0.0], [0.1, 0.2], [1.0, 1.0]])
        a, n = raster((2, 2), p, np.array([True, False, True]))
        np.testing.assert_array_equal(a, [[0.5, 0], [0, 1]])
        np.testing.assert_array_equal(n, [[2, 0], [0, 1]])
        with self.assertRaises(ValueError):
            raster((1, 1), p, np.ones(3, bool))

    def test_split_quarantine(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "artificial.npz"
            np.savez(
                path,
                split=np.array([0, 1, 2, 3, 4]),
                active=np.ones(5),
                count=np.full(5, 8),
                hits=np.full(5, 4),
            )
            record = arrays(path)
            np.testing.assert_array_equal(record["train"], [0, 1, 0, 0, 0])
            np.testing.assert_array_equal(record["validation"], [0, 0, 1, 0, 0])
            np.testing.assert_array_equal(arrays(path, True)["train"], [0, 1, 0, 0, 1])

    def test_tied_average_precision(self):
        t = np.array([1, 0, 1, 0], bool)
        self.assertEqual(ranking(t, np.ones(4))["ap"], 0.5)

    def test_score_and_output(self):
        inputs = np.tile(np.arange(16, dtype=np.uint8).reshape(4, 4, 1) * 17, (1, 1, 4))
        np.testing.assert_allclose(
            combine(inputs, weights()), inputs[:, :, 0] / 255, atol=1.0e-6
        )
        with tempfile.TemporaryDirectory() as d:
            dest = Path(d) / "out"
            write(dest, inputs, weights())
            broad, review, strict = [
                cv.imread(str(dest / f"{k}.png"), 0)
                for k in ["broad", "review", "strict"]
            ]
            self.assertTrue(np.all(strict <= review) and np.all(review <= broad))
            self.assertEqual(cv.imread(str(dest / "score.tif"), -1).dtype, np.uint16)
            with self.assertRaises(FileExistsError):
                write(dest, inputs, weights())
        with self.assertRaises(ValueError):
            combine(inputs[:, :, :3], weights())


if __name__ == "__main__":
    unittest.main()
