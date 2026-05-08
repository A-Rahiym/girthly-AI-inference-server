import io
from fastapi import APIRouter, WebSocket, WebSocketDisconnect
from PIL import Image
from app.services.detector import run_prediction

router = APIRouter()
@router.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket ):
    await websocket.accept()
    try:
        while True:
            data = await websocket.receive_bytes()
            model = websocket.app.state.model
            try:
                image = Image.open(io.BytesIO(data)).convert("RGB")
                detections = run_prediction(model, image)
                await websocket.send_json({
                    "message": "success" if detections else "no detections found",
                    "predictions": detections,
                })
            except Exception as e:
                await websocket.send_json({
                    "message": f"Error during prediction: {str(e)}",
                })
    except WebSocketDisconnect:
        print("WebSocket disconnected.")