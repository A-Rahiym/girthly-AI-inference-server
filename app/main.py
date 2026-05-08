from fastapi import FastAPI
from contextlib import asynccontextmanager
from app.core.model import get_model
from app.routes.predict import router as predict_router
from app.websockets.streams import router as websocket_router

@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.model = get_model()
    yield
app = FastAPI(lifespan=lifespan)
app.include_router(predict_router)
app.include_router(websocket_router)