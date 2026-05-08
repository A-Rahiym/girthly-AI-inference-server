# app/core/model.py
from functools import lru_cache

from ultralytics import YOLO

MODEL_PATH = "./model/best.pt"

@lru_cache(maxsize=1)
def get_model() -> YOLO:
    return YOLO(MODEL_PATH)