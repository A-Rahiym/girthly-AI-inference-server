import asyncio
import websockets
import cv2
import json

async def stream_video():
    uri = "ws://127.0.0.1:8000/ws"

    cap = cv2.VideoCapture(0)  # webcam

    async with websockets.connect(uri, max_size=10_000_000) as websocket:

        while True:
            ret, frame = cap.read()
            if not ret:
                break
            _, buffer = cv2.imencode(".jpg", frame)
            frame_bytes = buffer.tobytes()
            await websocket.send(frame_bytes)
            response = await websocket.recv()
            detections = json.loads(response)
            print(detections)
            cv2.imshow("Client Camera", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    cap.release()
    cv2.destroyAllWindows()
asyncio.run(stream_video())