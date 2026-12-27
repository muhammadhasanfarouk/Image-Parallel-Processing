import unittest

import torch

from image_pipeline import process_pipeline


class ImagePipelineTests(unittest.TestCase):
    def test_process_pipeline_matches_expected_pixel(self):
        first = torch.tensor([[[255, 0, 0]]], dtype=torch.uint8)
        second = torch.tensor([[[0, 0, 255]]], dtype=torch.uint8)
        result = process_pipeline(first, second, rgb_increase=0, gray_increase=0)
        self.assertEqual(result.tolist(), [[53]])

    def test_process_pipeline_rejects_non_cpu_inputs(self):
        first = torch.zeros((2, 2, 3), dtype=torch.uint8)
        with self.assertRaisesRegex(ValueError, "CPU"):
            process_pipeline(first.to("meta"), first)


if __name__ == "__main__":
    unittest.main()
