from dataclasses import dataclass


@dataclass(frozen=True)
class Experiment:
    code: str
    model: str
    augmentation: bool = False
    clahe: bool = False


EXPERIMENTS = {
    "E0": Experiment("E0", "yolo11n.pt"),
    "E1": Experiment("E1", "yolo11s.pt"),
    "E2": Experiment("E2", "yolo11s.pt", augmentation=True),
    "E3": Experiment("E3", "yolo11s.pt", clahe=True),
}
