import numpy as np
from PIL import Image
from app.core.model import get_model


def run_prediction(model, image: Image.Image):
    image_array = np.array(image)

    if image_array.ndim != 3:
        raise ValueError("Expected a 3-channel RGB image, but got a different number of channels.")

    results = model.predict(
        source=image_array,
        conf=0.25,
        save=False,
        save_txt=False,
        save_conf=False,
    )

    detections = []
    for result in results:
        for box in result.boxes:
            class_id = int(box.cls)
            class_name = model.names[class_id] if class_id < len(model.names) else "unknown"
            detections.append({"class_name": class_name})

    return detections