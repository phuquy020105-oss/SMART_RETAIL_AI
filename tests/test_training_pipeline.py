import importlib.util
import tempfile
import unittest
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]


def load_module(name, relative_path):
    spec = importlib.util.spec_from_file_location(name, ROOT / relative_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class ExperimentTests(unittest.TestCase):
    def test_experiment_catalog_has_required_four_experiments(self):
        module = load_module("experiments", "training/experiments.py")
        self.assertEqual(set(module.EXPERIMENTS), {"E0", "E1", "E2", "E3"})
        self.assertEqual(module.EXPERIMENTS["E1"].model, "yolo11s.pt")
        self.assertTrue(module.EXPERIMENTS["E2"].augmentation)
        self.assertTrue(module.EXPERIMENTS["E3"].clahe)


class ClaheTests(unittest.TestCase):
    def test_clahe_preserves_image_shape_and_channel_count(self):
        module = load_module("clahe", "training/prepare_clahe_dataset.py")
        image = np.full((32, 32, 3), 100, dtype=np.uint8)
        result = module.apply_clahe(image)
        self.assertEqual(result.shape, image.shape)
        self.assertEqual(result.dtype, image.dtype)


if __name__ == "__main__":
    unittest.main()
