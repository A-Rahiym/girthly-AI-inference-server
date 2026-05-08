from fastapi import FastAPI, WebSocket, WebSocketDisconnect , UploadFile, File
from ultralytics import YOLO
import numpy as np
import io
from PIL import Image


app = FastAPI()
model = None


@app.on_event("startup")
def load_model():
    print("Loading model...")
    global model
    model = YOLO("best.pt")
    print("Model loaded successfully.")
    

def run_prediction(image):
    image = np.array(image)
    if image.ndim != 3:
        raise ValueError("Expected a 3-channel RGB image, but got a different number of channels.")

    results = model.predict(source=image, conf=0.25, save=False, save_txt=False, save_conf=False)

    detections = []
    for r in results:
        for box in r.boxes:
            class_id = int(box.cls)
            class_name = model.names[class_id] if class_id < len(model.names) else "unknown"
            detections.append({"class_name": class_name})

    if len(detections) == 0:
        return "No detections found......"
    else:
        return detections
    
@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    print("Received prediction request.")
    try:
        image = await file.read()
        image = Image.open(io.BytesIO(image)).convert("RGB")
        print(f"Received image: {image}")
        detections = run_prediction(image)
        
        return {
            "message": "success",
            "predictions": detections
        }
    
    except Exception as e:
        print(f"Error during prediction: {e}")
        return {"message": f"Error during prediction: {str(e)}"}
    
    



@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    await websocket.accept()
    try:
        while True:
            data = await websocket.receive_bytes()
            print("Received data via WebSocket.")
            try:
                image = Image.open(io.BytesIO(data)).convert("RGB")
                detections = run_prediction(image)
                await websocket.send_json({
                    "message": "success",
                    "predictions": detections
                })
            except Exception as e:
                print(f"Error during WebSocket prediction: {e}")
                await websocket.send_json({
                    "message": f"Error during prediction: {str(e)}"
                })
        

    except WebSocketDisconnect:
        print("WebSocket disconnected.")