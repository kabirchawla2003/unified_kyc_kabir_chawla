"""CPU-only OCR helpers for detected KYC field crops."""

from __future__ import annotations

import re
from typing import Any

import numpy as np
from PIL import Image


def build_reader():
    import easyocr
    return easyocr.Reader(["en"], gpu=False, verbose=False)


def extract_text(reader: Any, image: Image.Image, box_xyxy: list[float]) -> str:
    x1, y1, x2, y2 = box_xyxy
    mx, my = max(2, 0.03 * (x2 - x1)), max(2, 0.20 * (y2 - y1))
    crop = image.crop((max(0, int(x1-mx)), max(0, int(y1-my)), min(image.width, int(x2+mx)), min(image.height, int(y2+my))))
    return " ".join(reader.readtext(np.asarray(crop), detail=0, paragraph=True)).strip()


def validate_pii(text: str, document: str) -> dict[str, object]:
    if document == "pan":
        value = re.sub(r"[^A-Za-z0-9]", "", text).upper()
        valid = bool(re.fullmatch(r"[A-Z]{5}[0-9]{4}[A-Z]", value))
    else:
        value = re.sub(r"\D", "", text)
        valid = len(value) == 12
    return {"normalized": value, "format_valid": valid}
