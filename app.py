"""
Bangladeshi Taka Note Detection - REST API
============================================

Single-file application containing:
  1) Model loading (YOLOv11 weights from Phase-1)
  2) Inference pipeline (single image -> classes, confidences, boxes)
  3) FastAPI REST API exposing POST /predict
  4) A CLI mode for standalone single-image inference/demo

USAGE
-----
Run as an API server:
    uvicorn app:app --host 0.0.0.0 --port 8000
    (or simply:  python app.py --serve)

Run as a CLI demo on a single image (Task 1 requirement):
    python app.py --image sample.jpg

Environment variables:
    MODEL_WEIGHTS_PATH   Path to the trained YOLOv11 .pt file (default: "weights/best.pt")
    CONF_THRESHOLD        Minimum confidence to keep a detection (default: 0.25)
"""

import os
import io
import sys
import argparse
import logging
from typing import List, Dict, Any

from PIL import Image, UnidentifiedImageError

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("taka-detector")

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
MODEL_WEIGHTS_PATH = os.environ.get("MODEL_WEIGHTS_PATH", "weights/best.pt")
CONF_THRESHOLD = float(os.environ.get("CONF_THRESHOLD", "0.25"))
ALLOWED_CONTENT_TYPES = {"image/jpeg", "image/jpg", "image/png"}
MAX_UPLOAD_SIZE_MB = 10


# ---------------------------------------------------------------------------
# 1) MODEL LOADING
# ---------------------------------------------------------------------------
class TakaDetector:
    """
    Wraps the trained YOLOv11 model (from Phase-1) and exposes a clean
    single-image inference method that returns plain Python types
    (ready to be serialized to JSON).
    """

    def __init__(self, weights_path: str, conf_threshold: float = 0.25):
        self.weights_path = weights_path
        self.conf_threshold = conf_threshold
        self.model = None
        self._load_model()

    def _load_model(self) -> None:
        """Load YOLOv11 weights using the ultralytics package."""
        if not os.path.exists(self.weights_path):
            logger.warning(
                "Model weights not found at '%s'. The API will start, but "
                "/predict will return a 503 until valid weights are provided.",
                self.weights_path,
            )
            self.model = None
            return

        try:
            from ultralytics import YOLO  # imported lazily so CLI --help works without it
            self.model = YOLO(self.weights_path)
            logger.info("Loaded YOLOv11 model from '%s'", self.weights_path)
        except Exception as exc:  # pragma: no cover
            logger.exception("Failed to load model weights: %s", exc)
            self.model = None

    @property
    def is_ready(self) -> bool:
        return self.model is not None

    # -----------------------------------------------------------------
    # 2) INFERENCE PIPELINE
    # -----------------------------------------------------------------
    def predict(self, image: Image.Image) -> List[Dict[str, Any]]:
        """
        Run object detection on a single PIL image.

        Returns a list of detections, each formatted as:
            {
                "class_name": "50_taka",
                "confidence": 0.93,
                "bbox": {"x1": 12.3, "y1": 45.6, "x2": 210.4, "y2": 340.1}
            }
        """
        if not self.is_ready:
            raise RuntimeError("Model is not loaded. Check MODEL_WEIGHTS_PATH.")

        results = self.model.predict(
            source=image,
            conf=self.conf_threshold,
            verbose=False,
        )

        detections: List[Dict[str, Any]] = []
        if not results:
            return detections

        result = results[0]
        names = result.names  # class-id -> class-name mapping

        for box in result.boxes:
            cls_id = int(box.cls[0].item())
            conf = float(box.conf[0].item())
            x1, y1, x2, y2 = [float(v) for v in box.xyxy[0].tolist()]

            detections.append({
                "class_name": names.get(cls_id, str(cls_id)),
                "confidence": round(conf, 4),
                "bbox": {
                    "x1": round(x1, 2),
                    "y1": round(y1, 2),
                    "x2": round(x2, 2),
                    "y2": round(y2, 2),
                },
            })

        # Highest-confidence detections first
        detections.sort(key=lambda d: d["confidence"], reverse=True)
        return detections


# Single shared model instance used by the API
detector = TakaDetector(MODEL_WEIGHTS_PATH, CONF_THRESHOLD)


# ---------------------------------------------------------------------------
# 3) REST API
# ---------------------------------------------------------------------------
from fastapi import FastAPI, UploadFile, File, HTTPException, status
from fastapi.responses import JSONResponse

app = FastAPI(
    title="Bangladeshi Taka Note Detection API",
    description="Detects and classifies Bangladeshi Taka note denominations in an image using a YOLOv11 model.",
    version="1.0.0",
)


@app.get("/health", tags=["Health"])
def health_check():
    """Simple liveness/readiness probe."""
    return {
        "status": "ok",
        "model_loaded": detector.is_ready,
        "weights_path": MODEL_WEIGHTS_PATH,
    }


@app.post("/predict", tags=["Inference"])
async def predict(file: UploadFile = File(...)):
    """
    Detect Taka note denominations in an uploaded image.

    - **file**: JPEG or PNG image
    - **returns**: detected class names, confidence scores, and bounding boxes
    """
    # ---- Validate model availability ----
    if not detector.is_ready:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"Model weights not found/loaded at '{MODEL_WEIGHTS_PATH}'.",
        )

    # ---- Validate input presence & type ----
    if file is None:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="No file uploaded.")

    if file.content_type not in ALLOWED_CONTENT_TYPES:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Unsupported content type '{file.content_type}'. Only JPEG/PNG are allowed.",
        )

    raw_bytes = await file.read()

    if len(raw_bytes) == 0:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Uploaded file is empty.")

    if len(raw_bytes) > MAX_UPLOAD_SIZE_MB * 1024 * 1024:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=f"File exceeds max size of {MAX_UPLOAD_SIZE_MB} MB.",
        )

    # ---- Decode image ----
    try:
        image = Image.open(io.BytesIO(raw_bytes)).convert("RGB")
    except UnidentifiedImageError:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded file is not a valid image.",
        )

    # ---- Run inference ----
    try:
        detections = detector.predict(image)
    except Exception as exc:
        logger.exception("Inference failed: %s", exc)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Inference failed on the server.",
        )

    return JSONResponse(
        status_code=status.HTTP_200_OK,
        content={
            "filename": file.filename,
            "detections": detections,
            "count": len(detections),
        },
    )


# ---------------------------------------------------------------------------
# 4) CLI DEMO MODE (single image inference, Task 1 deliverable)
# ---------------------------------------------------------------------------
def run_cli_demo(image_path: str) -> None:
    if not detector.is_ready:
        print(f"[ERROR] Model weights not found/loaded at '{MODEL_WEIGHTS_PATH}'.")
        sys.exit(1)

    if not os.path.exists(image_path):
        print(f"[ERROR] Image not found: {image_path}")
        sys.exit(1)

    image = Image.open(image_path).convert("RGB")
    detections = detector.predict(image)

    print(f"\nInference results for: {image_path}")
    print("-" * 50)
    if not detections:
        print("No Taka notes detected.")
    for i, det in enumerate(detections, start=1):
        print(
            f"{i}. {det['class_name']}  "
            f"conf={det['confidence']:.2f}  "
            f"bbox=({det['bbox']['x1']}, {det['bbox']['y1']}, "
            f"{det['bbox']['x2']}, {det['bbox']['y2']})"
        )
    print("-" * 50)


def main():
    parser = argparse.ArgumentParser(description="Bangladeshi Taka Note Detection")
    parser.add_argument("--image", type=str, help="Path to a single image for CLI inference demo.")
    parser.add_argument("--serve", action="store_true", help="Start the FastAPI server with uvicorn.")
    parser.add_argument("--host", type=str, default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()

    if args.image:
        run_cli_demo(args.image)
    elif args.serve:
        import uvicorn
        uvicorn.run("app:app", host=args.host, port=args.port, reload=False)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
