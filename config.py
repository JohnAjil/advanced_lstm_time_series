from dataclasses import dataclass

@dataclass
class Config:
    window: int = 60
    batch_size: int = 32
    epochs: int = 50
    patience: int = 8
    model_dir: str = "models"
