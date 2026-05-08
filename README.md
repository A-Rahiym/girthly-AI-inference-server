# Girthly AI Server

FastAPI server for running YOLO image predictions over HTTP and WebSocket.

## Project Layout

```text
girthlyAi/
  server.py
  app/
    main.py
    core/
      model.py
    routes/
      predict.py
    websockets/
      streams.py
  model/
    best.pt
  requirements.txt
```

## Requirements

- Python 3.12+
- A virtual environment
- The model file at `./model/best.pt`

## Setup

1. Activate the virtual environment:

```bash
source grithly/bin/activate
```

2. Install dependencies:

```bash
pip install -r requirements.txt
```

## Run the Server

The app is started through `server.py`.

### Option 1: FastAPI dev server

```bash
fastapi dev server.py
```

### Option 2: Uvicorn

```bash
uvicorn server:app --reload
```

## Available Routes

- `POST /predict` - upload an image file and get detections back
- `WS /ws` - send raw image bytes and receive detections in real time

## Example HTTP Request

```bash
curl -X POST "http://127.0.0.1:8000/predict" \
  -F "file=@path/to/image.jpg"
```

## WebSocket Client

The included `test.py` file is a simple webcam streaming client. It connects to:

```text
ws://127.0.0.1:8000/ws
```

Run it after the server is up:

```bash
python test.py
```

## Notes

- The model is loaded once during app startup.
- Prediction logic lives in `app/services/detector.py`.
- If you move the model file, update `MODEL_PATH` in `app/core/model.py`.
