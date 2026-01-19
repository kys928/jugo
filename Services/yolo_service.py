from __future__ import annotations
import os
import threading
import tempfile
import time
from typing import Any, Dict, List, Optional
from PIL import Image
import numpy as np

try:
    from ultralytics import YOLO  # type: ignore
except Exception:
    YOLO = None  # Will raise at load time


class ModelNotLoadedError(RuntimeError):
    pass


class YOLOModelManager:
    """
    Thread-safe lazy loader for a single Ultralytics YOLO model instance.

    Environment variables:
    - YOLO_WEIGHTS: path or model name (default: "yolov8n.pt")
    - YOLO_DEVICE:  device index or "cpu" (default: auto)
    """

    _instance: Optional[YOLOModelManager] = None
    _lock = threading.Lock()

    def __init__(self) -> None:
        env_weights = os.getenv("YOLO_WEIGHTS")
        env_device = os.getenv("YOLO_DEVICE")

        print(f"🔍 YOLO_WEIGHTS env variable: {env_weights}")
        print(f"🔍 YOLO_DEVICE env variable: {env_device}")

        self._model = None
        self._model_lock = threading.Lock()
        # Accept relative path from .env; fallback chain if missing
        requested = env_weights or "app/models/yolo/YOLO-Final.pt"
        candidates = [
            requested,
            os.path.abspath(requested),
            "app/models/yolo/best.pt",
            os.path.join(os.getcwd(), "app", "models", "yolo", "best.pt"),
            "yolov8n.pt",  # final generic fallback shipped by ultralytics
        ]
        chosen = None
        for p in candidates: 
            if isinstance(p, str) and os.path.exists(p):
                chosen = p
                break
        if chosen is None:
            print("⚠️ No YOLO weights found in candidates, defaulting to 'yolov8n.pt'.")
            chosen = "yolov8n.pt"
        if requested != chosen:
            print(f"🔁 YOLO weights requested '{requested}' not found; using '{chosen}'.")
        self._weights = chosen
        self._device = env_device or None  # None lets Ultralytics decide

        print(f"🧩 Final YOLO weights path being used: {self._weights}")

    @classmethod
    def instance(cls) -> YOLOModelManager:
        with cls._lock:
            if cls._instance is None:
                cls._instance = cls()
        return cls._instance

    def load(self) -> None:
        if self._model is not None:
            return
        if YOLO is None:
            raise ImportError("Ultralytics YOLO is not installed.")
        with self._model_lock:
            if self._model is None:
                print(f"🟡 Loading YOLO model from {self._weights} ...")
                self._model = YOLO(self._weights)
                print(f"✅ YOLO model loaded successfully from: {self._weights}")

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    @property
    def class_names(self) -> List[str]:
        if not self._model:
            raise ModelNotLoadedError("Model not loaded")
        names_map = getattr(self._model, "names", None)
        if isinstance(names_map, dict):
            return [names_map[i] for i in sorted(names_map.keys())]
        return list(names_map) if names_map else []

    def predict(
        self,
        image: Image.Image,
        conf: float = 0.15,
        iou: float = 0.7,
        imgsz: int = 1024,
        return_img: bool = False,
    ) -> Dict[str, Any]:
        """Run inference on a single PIL image and return structured results."""
        if not self._model:
            raise ModelNotLoadedError("Model not loaded")

        print(f"🧠 [YOLO Predict] Using confidence threshold: {conf}")

        # === Save as PNG to preserve colors ===
        tmp_file = tempfile.NamedTemporaryFile(suffix=".png", delete=False)
        image.save(tmp_file.name, format="PNG")
        tmp_path = tmp_file.name
        print(f"💾 Saved temporary PNG for YOLO at: {tmp_path}")

        # === Run YOLO on the file path ===
        res_list = self._model.predict(
            tmp_path,
            imgsz=imgsz,
            conf=conf,
            iou=iou,
            device=self._device,
            save=False,
            stream=False,
            verbose=False,
        )

        # === Try to clean up ===
        time.sleep(0.3)
        try:
            os.remove(tmp_path)
            print(f"🧹 Deleted temporary image: {tmp_path}")
        except Exception as e:
            print(f"⚠️ Could not delete temp file (will auto-clean later): {e}")

        # === Parse detections ===
        if not res_list:
            print("⚠️ YOLO returned empty result list.")
            return {"width": image.width, "height": image.height, "detections": []}

        r = res_list[0]
        W, H = int(r.orig_shape[1]), int(r.orig_shape[0])
        names = getattr(self._model, "names", {})

        detections: List[Dict[str, Any]] = []
        if r.boxes is not None and len(r.boxes) > 0:
            xyxy = r.boxes.xyxy.cpu().numpy()
            cls = r.boxes.cls.cpu().numpy()
            confs = r.boxes.conf.cpu().numpy()

            print(f"🧩 Raw YOLO boxes count: {len(r.boxes)}")
            print(f"📦 Confidence scores: {np.round(confs, 5)}")

            for (x1, y1, x2, y2), c, p in zip(xyxy, cls, confs):
                detections.append(
                    {
                        "class": names.get(int(c), str(int(c)))
                        if isinstance(names, dict)
                        else str(int(c)),
                        "class_id": int(c),
                        "conf": float(p),
                        "bbox_xyxy": [float(x1), float(y1), float(x2), float(y2)],
                        "bbox_norm": [
                            float(x1) / W,
                            float(y1) / H,
                            float(x2) / W,
                            float(y2) / H,
                        ],
                    }
                )
        else:
            print("⚠️ No boxes detected by YOLO model.")

        # === Diagnostic: check low-confidence predictions ===
        if len(detections) == 0:
            print("🔍 [DEBUG] Re-running YOLO with conf=0.001 to inspect raw predictions...")
            debug_res = self._model.predict(
                tmp_path,
                imgsz=imgsz,
                conf=0.001,
                iou=iou,
                device=self._device,
                save=False,
                stream=False,
                verbose=False,
            )
            if debug_res and debug_res[0].boxes is not None and len(debug_res[0].boxes) > 0:
                raw_confs = debug_res[0].boxes.conf.cpu().numpy()
                print(f"🔍 [DEBUG] Low-conf detection attempt -> {len(raw_confs)} boxes, confs={np.round(raw_confs, 5)}")
            else:
                print("🔍 [DEBUG] No boxes even at conf=0.001")

        # === Optional auto-retry at lower confidence ===
        if len(detections) == 0 and conf > 0.05:
            print("⚠️ No boxes found — retrying automatically with lower confidence (0.05)...")
            return self.predict(image, conf=0.05, iou=iou, imgsz=imgsz, return_img=return_img)

        # === Output ===
        out: Dict[str, Any] = {"width": W, "height": H, "detections": detections}
        if return_img:
            plotted = r.plot()
            out["annotated_image"] = Image.fromarray(plotted)
        return out
