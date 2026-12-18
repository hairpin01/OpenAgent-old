"""Image input handling for Telegram media and OpenAI-compatible chat."""

from __future__ import annotations

import base64
import mimetypes
from dataclasses import dataclass
from typing import Any

MAX_IMAGE_BYTES = 20 * 1024 * 1024
SUPPORTED_IMAGE_TYPES = {"image/jpeg", "image/png", "image/webp", "image/gif"}


@dataclass(frozen=True)
class ImageInput:
    data: bytes
    mime_type: str


def image_mime_type(message: Any) -> str | None:
    document = message.document
    if document is not None:
        mime_type = (document.mime_type or "").split(";", 1)[0].strip().lower()
        if mime_type.startswith("image/"):
            return mime_type
        if not mime_type:
            guessed = mimetypes.guess_type(message.file.name or "")[0]
            return guessed if guessed and guessed.startswith("image/") else None
        return None
    return "image/jpeg" if message.photo is not None else None


def prepare_image(data: bytes, mime_type: str) -> ImageInput:
    mime_type = mime_type.split(";", 1)[0].strip().lower()
    if not data or len(data) > MAX_IMAGE_BYTES:
        raise ValueError("Image is empty or exceeds the 20 MiB limit.")
    if mime_type not in SUPPORTED_IMAGE_TYPES:
        raise ValueError(f"Unsupported image MIME type: {mime_type or 'unknown'}.")
    return ImageInput(data, mime_type)


def attach_images(prompt: str, images: list[ImageInput]) -> list[dict[str, Any]]:
    parts: list[dict[str, Any]] = [{"type": "text", "text": prompt}]
    for image in images:
        encoded = base64.b64encode(image.data).decode("ascii")
        parts.append({
            "type": "image_url",
            "image_url": {"url": f"data:{image.mime_type};base64,{encoded}"},
        })
    return parts
