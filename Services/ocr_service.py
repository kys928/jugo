from __future__ import annotations
import threading
from typing import Any, Dict, List, Optional

import numpy as np
from PIL import Image, ImageDraw, ImageFont

try:
    from rapidocr_onnxruntime import RapidOCR  # type: ignore
except Exception:
    RapidOCR = None  # type: ignore


class OCRNotAvailableError(RuntimeError):
    pass


class OCRModelManager:
    """Thread-safe lazy loader for a RapidOCR instance (pre-packed default models)."""

    _instance: Optional["OCRModelManager"] = None
    _lock = threading.Lock()

    def __init__(self) -> None:
        self._ocr: Optional[RapidOCR] = None  # type: ignore
        self._model_lock = threading.Lock()

    @classmethod
    def instance(cls) -> "OCRModelManager":
        with cls._lock:
            if cls._instance is None:
                cls._instance = cls()
        return cls._instance

    def load(self) -> None:
        if self._ocr is not None:
            return
        if RapidOCR is None:
            raise ImportError(
                "rapidocr_onnxruntime is not installed. Install: pip install rapidocr-onnxruntime"
            )

        with self._model_lock:
            if self._ocr is None:
                # ✅ Pre-packed default RapidOCR models
                self._ocr = RapidOCR()
                print("✅ RapidOCR loaded successfully (pre-packed default models).")

    @property
    def is_loaded(self) -> bool:
        return self._ocr is not None

    def run(self, image: Image.Image) -> Dict[str, Any]:
        if self._ocr is None:
            raise OCRNotAvailableError("OCR model not loaded")

        # RapidOCR usually expects numpy image (often BGR like OpenCV)
        rgb = np.array(image.convert("RGB"))
        bgr = rgb[:, :, ::-1].copy()

        result, _ = self._ocr(bgr)

        lines: List[Dict[str, Any]] = []
        if result:
            # result items: (dt_box, text, score)
            for dt_box, text, score in result:
                xs = [p[0] for p in dt_box]
                ys = [p[1] for p in dt_box]
                x1, y1, x2, y2 = float(min(xs)), float(min(ys)), float(max(xs)), float(max(ys))

                lines.append(
                    {
                        "text": str(text),
                        "conf": float(score),
                        "polygon": [[float(px), float(py)] for px, py in dt_box],
                        "bbox_xyxy": [x1, y1, x2, y2],
                    }
                )

        return {"width": image.width, "height": image.height, "lines": lines}

    def visualize(self, image: Image.Image, ocr_result: Dict[str, Any]) -> Image.Image:
        # Simple visualization without paddleocr dependency
        vis = image.convert("RGB").copy()
        draw = ImageDraw.Draw(vis)

        try:
            font = ImageFont.load_default()
        except Exception:
            font = None  # type: ignore

        for line in ocr_result.get("lines", []):
            poly = line.get("polygon", [])
            txt = line.get("text", "")
            conf = line.get("conf", 0.0)

            if poly and len(poly) >= 4:
                pts = [(p[0], p[1]) for p in poly]
                draw.line(pts + [pts[0]], width=2)

                x, y = pts[0]
                label = f"{txt} ({conf:.2f})"
                draw.text((x, max(0, y - 12)), label, font=font)

        return vis
