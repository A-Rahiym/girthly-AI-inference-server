import litserve as ls
import numpy as np
from PIL import Image
import io
from ultralytics import YOLO

class TestAPI(ls.LitAPI):
    def __init__(self):
        super().__init__(enable_async=True)
        
    def setup(self, device):
        print("setup HIT")
        self.model = YOLO("best.pt")
        print("Model loaded successfully")
        pass

    async def decode_request(self, request):
        print("decode_request HIT")

        file = request["file"]
        image_bytes = await file.read() if hasattr(file, "read") else file

        image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        print(f"Received image: {image}")
        return image

    async def predict(self, image):
        print("predict HIT")

        image = np.array(image)
        if image.ndim != 3:  
            raise ValueError("Expected a 3-channel RGB image, but got a different number of channels.")

        print(f"Image shape: {image.shape}")
        print(f"Image dtype: {image.dtype}")
        results = self.model.predict(source=image, conf=0.25, save=False, save_txt=False, save_conf=False)
        detections = []
        for r in results:
            for box in r.boxes:
                class_id = int(box.cls)
                class_name = self.model.names[class_id] if class_id < len(self.model.names) else "unknown"
                detections.append({
                    "class_name": class_name,
                })
        if len(detections) == 0:
            return "No detections found......"
        else:          
            return detections
    
    async def encode_response(self, output):
        return {
            "message": "success",
            "predictions": output
        }
    async def encode_response(self, output):
        return output

if __name__ == "__main__":
    server = ls.LitServer(TestAPI())
    server.run(port=8000)