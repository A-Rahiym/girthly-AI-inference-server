import io

from fastapi import UploadFile
from PIL import Image


def image_from_bytes(data: bytes) -> Image.Image:
    return Image.open(io.BytesIO(data)).convert("RGB")


async def image_from_upload(file: UploadFile) -> Image.Image:
    contents = await file.read()
    return image_from_bytes(contents)