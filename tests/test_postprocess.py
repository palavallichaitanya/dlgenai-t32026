import unittest

import numpy as np

import postprocess


class RleTests(unittest.TestCase):
    def test_column_major_rle_round_trip(self):
        mask = np.zeros((postprocess.HEIGHT, postprocess.WIDTH), dtype=bool)
        mask[3:7, 11:15] = True
        self.assertTrue(np.array_equal(mask, postprocess.decode_rle(postprocess.encode_rle(mask))))

    def test_empty_mask_encodes_to_empty_string(self):
        mask = np.zeros((postprocess.HEIGHT, postprocess.WIDTH), dtype=bool)
        self.assertEqual(postprocess.encode_rle(mask), "")


class ThresholdTests(unittest.TestCase):
    def test_minimum_area_removes_small_eight_connected_regions(self):
        probabilities = np.zeros((4, postprocess.HEIGHT, postprocess.WIDTH), dtype=np.float32)
        probabilities[0, 10:12, 10:12] = 0.9
        probabilities[0, 30:33, 30:33] = 0.9
        thresholds = [0.5, 0.5, 0.5, 0.5]
        minimum_areas = [5, 0, 0, 0]

        result = postprocess.apply_thresholds(probabilities, thresholds, minimum_areas)

        self.assertEqual(int(result.masks[0].sum()), 9)

    def test_rejects_malformed_rle(self):
        with self.assertRaises(ValueError):
            postprocess.decode_rle("1 2 3")


if __name__ == "__main__":
    unittest.main()
