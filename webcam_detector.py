"""Run live plant leaf classification from a webcam with a centered square ROI."""
from __future__ import annotations

import argparse
from collections import deque
import json
import time
from pathlib import Path

import cv2
import numpy as np
import tensorflow as tf

IMAGE_SIZE = (224, 224)


def load_labels(path: Path) -> list[str]:
    labels = json.loads(path.read_text(encoding="utf-8"))
    return labels


def load_calibration(path: Path) -> tuple[float, float]:
    data = json.loads(path.read_text(encoding="utf-8"))
    temperature = float(data.get("temperature", 1.0))
    threshold = float(data.get("recommended_confidence_threshold", 0.50))
    return temperature, threshold


def apply_temperature(scores: np.ndarray, temperature: float) -> np.ndarray:
    log_scores = np.log(np.clip(scores, 1e-8, 1.0)) / temperature
    log_scores -= log_scores.max()
    calibrated = np.exp(log_scores)
    return calibrated / calibrated.sum()


class Predictor:
    def __init__(self, model_path: Path) -> None:
        self.is_tflite = model_path.suffix.lower() == ".tflite"
        if self.is_tflite:
            self.interpreter = tf.lite.Interpreter(model_path=str(model_path))
            self.interpreter.allocate_tensors()
            self.input_info = self.interpreter.get_input_details()[0]
            self.output_info = self.interpreter.get_output_details()[0]
        else:
            self.model = tf.keras.models.load_model(model_path, compile=False)

    def predict(self, roi_bgr: np.ndarray) -> np.ndarray:
        rgb = cv2.cvtColor(cv2.resize(roi_bgr, IMAGE_SIZE), cv2.COLOR_BGR2RGB)
        batch = np.expand_dims(rgb.astype(np.float32), axis=0)
        if not self.is_tflite:
            return self.model.predict(batch, verbose=0)[0]
        self.interpreter.set_tensor(self.input_info["index"], batch)
        self.interpreter.invoke()
        return self.interpreter.get_tensor(self.output_info["index"])[0]


def centered_roi(frame: np.ndarray, fraction: float) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    height, width = frame.shape[:2]
    side = int(min(height, width) * fraction)
    x1, y1 = (width - side) // 2, (height - side) // 2
    return frame[y1 : y1 + side, x1 : x1 + side], (x1, y1, x1 + side, y1 + side)


def leaf_candidate_metrics(roi_bgr: np.ndarray) -> tuple[float, float]:
    hsv = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2HSV)
    green = cv2.inRange(hsv, np.array([20, 35, 30]), np.array([100, 255, 255]))
    yellow_or_brown = cv2.inRange(hsv, np.array([5, 35, 20]), np.array([35, 255, 240]))
    mask = cv2.bitwise_or(green, yellow_or_brown)
    kernel = np.ones((7, 7), dtype=np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    component_count, _, statistics, _ = cv2.connectedComponentsWithStats(mask)
    largest_area = int(statistics[1:, cv2.CC_STAT_AREA].max()) if component_count > 1 else 0
    coverage = largest_area / float(roi_bgr.shape[0] * roi_bgr.shape[1])
    sharpness = float(cv2.Laplacian(cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var())
    return coverage, sharpness


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--labels", type=Path, default=None)
    parser.add_argument("--camera", default="0")
    parser.add_argument("--roi-fraction", type=float, default=0.70)
    parser.add_argument("--threshold", type=float, default=None)
    parser.add_argument("--calibration", type=Path, default=None)
    parser.add_argument("--stable-frames", type=int, default=15)
    parser.add_argument("--min-leaf-coverage", type=float, default=0.28)
    parser.add_argument("--min-sharpness", type=float, default=45.0)
    args = parser.parse_args()

    label_path = args.labels or args.model.with_name(f"{args.model.stem}_labels.json")
    labels = load_labels(label_path)
    
    default_calibration = args.model.with_name(f"{args.model.stem}_calibration.json")
    calibration_path = args.calibration or (default_calibration if default_calibration.is_file() else None)
    
    temperature, calibrated_threshold = (1.0, 0.50)
    if calibration_path is not None:
        temperature, calibrated_threshold = load_calibration(calibration_path)
        print(f"Using calibration: temperature={temperature:.2f}, threshold={calibrated_threshold:.2f}")
        
    confidence_threshold = args.threshold if args.threshold is not None else calibrated_threshold
    
    predictor = Predictor(args.model)
    source: int | str = int(args.camera) if args.camera.isdigit() else args.camera
    camera = cv2.VideoCapture(source)

    last_time = time.perf_counter()
    score_history: deque[np.ndarray] = deque(maxlen=args.stable_frames)
    class_history: deque[int] = deque(maxlen=args.stable_frames)
    locked_result: tuple[str, float] | None = None
    
    try:
        while True:
            ok, frame = camera.read()
            if not ok:
                break
            roi, (x1, y1, x2, y2) = centered_roi(frame, args.roi_fraction)
            if locked_result is None:
                coverage, sharpness = leaf_candidate_metrics(roi)
                if coverage < args.min_leaf_coverage or sharpness < args.min_sharpness:
                    score_history.clear()
                    class_history.clear()
                    confidence = 0.0
                    disease = "Show a sharp leaf in the square"
                    color = (0, 80, 255)
                    status = f"Leaf check: {coverage:.0%} coverage | sharpness {sharpness:.0f}"
                else:
                    scores = apply_temperature(predictor.predict(roi), temperature)
                    index = int(np.argmax(scores))
                    score_history.append(scores)
                    class_history.append(index)
                    averaged_scores = np.mean(score_history, axis=0)
                    index = int(np.argmax(averaged_scores))
                    confidence = float(averaged_scores[index])
                    runner_up = float(np.partition(averaged_scores, -2)[-2])
                    agreement = class_history.count(index) / len(class_history)
                    ready = len(score_history) == args.stable_frames
                    confident = confidence >= confidence_threshold and (confidence - runner_up) >= 0.12
                    if ready and confident and agreement >= 0.80:
                        locked_result = (labels[index], confidence)
                        disease, confidence = locked_result
                        color = (40, 220, 40)
                        status = "Result locked - press r for next leaf"
                    else:
                        disease = "Scanning - hold leaf still"
                        color = (0, 180, 255)
                        status = f"Frames {len(score_history)}/{args.stable_frames} | agreement {agreement:.0%}"
            else:
                disease, confidence = locked_result
                color = (40, 220, 40)
                status = "Result locked - press r for next leaf"
                
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            cv2.putText(frame, f"{disease}: {confidence:.1%}", (20, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.75, color, 2)
            now = time.perf_counter()
            fps = 1 / max(now - last_time, 1e-6)
            last_time = now
            cv2.putText(frame, status, (20, 65), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)
            cv2.putText(frame, f"{fps:.1f} FPS | r: reset | q: quit", (20, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
            cv2.imshow("Plant Disease Detection", frame)
            
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord("r"):
                locked_result = None
                score_history.clear()
                class_history.clear()
    finally:
        camera.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()