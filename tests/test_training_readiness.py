import importlib.util
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def load_conversion_module():
    path = ROOT / "preprocessing" / "02_build_detection_dataset.py"
    spec = importlib.util.spec_from_file_location("build_detection", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_training_module():
    path = ROOT / "training" / "train_yolo.py"
    spec = importlib.util.spec_from_file_location("train_yolo", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class DetectionConfigTests(unittest.TestCase):
    def test_generated_yaml_uses_paths_relative_to_its_own_directory(self):
        module = load_conversion_module()

        config = module.build_detection_config(["tea", "coffee"])

        self.assertNotIn("path", config)
        self.assertEqual(config["train"], "train/images")
        self.assertEqual(config["val"], "valid/images")
        self.assertEqual(config["test"], "test/images")
        self.assertEqual(config["nc"], 2)


class TrainingCommandTests(unittest.TestCase):
    def test_default_command_targets_yolo11s_and_reproducible_settings(self):
        module = load_training_module()

        args = module.build_parser().parse_args([])
        kwargs = module.build_train_kwargs(args)

        self.assertEqual(args.model, "yolo11s.pt")
        self.assertEqual(kwargs["epochs"], 100)
        self.assertEqual(kwargs["imgsz"], 640)
        self.assertEqual(kwargs["batch"], 16)
        self.assertEqual(kwargs["seed"], 42)
        self.assertTrue(kwargs["deterministic"])


if __name__ == "__main__":
    unittest.main()
