import io
from urllib import request
from fastapi import APIRouter, File, UploadFile
from PIL import Image
from app.services.detector import run_prediction
router = APIRouter()
@router.post("/predict")
async def predict(file: UploadFile = File(...)):
    print("Received prediction request.")
    try:
        data = await file.read()
        image = Image.open(io.BytesIO(data)).convert("RGB")
        model = request.app.state.model
        detections = run_prediction(model, image)

        return {
            "message": "success" if detections else "no detections found",
            "predictions": detections,
        }
    except Exception as e:
        print(f"Error during prediction: {e}")
        return {"message": f"Error during prediction: {str(e)}"}