from __future__ import annotations

import csv
import json
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np

from app import ModelManager, AppConfig, EmojiPngRenderer
from classifier import PrototypeClassifier
from constants import FEATURE_NAMES, EMOJIS, NUM_FEATURES
from feature_extractor import BlendshapeFeatureExtractor
from prototypes import P


# =========================
# 설정
# =========================
DATASET_DIR = Path("/Users/yeon/Desktop/emoji_blendshape_project/assets/archive-2/images")      # 네 데이터셋 루트 폴더로 변경
OUTPUT_DIR = Path("batch_results")
MODEL_PATH = "models/face_landmarker.task"

IMAGE_EXTS = {".jpg", ".jpeg", ".png"}


# =========================
# MediaPipe IMAGE mode 분석기
# =========================
class StaticImageFaceAnalyzer:
    def __init__(self, model_path: str) -> None:
        model_path = ModelManager.ensure_model(model_path)

        BaseOptions = mp.tasks.BaseOptions
        FaceLandmarker = mp.tasks.vision.FaceLandmarker
        FaceLandmarkerOptions = mp.tasks.vision.FaceLandmarkerOptions
        RunningMode = mp.tasks.vision.RunningMode

        options = FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(model_path)),
            running_mode=RunningMode.IMAGE,
            num_faces=1,
            output_face_blendshapes=True,
            output_facial_transformation_matrixes=False,
        )
        self.landmarker = FaceLandmarker.create_from_options(options)
        self.extractor = BlendshapeFeatureExtractor()

    def close(self) -> None:
        self.landmarker.close()

    def analyze(self, image_path: Path):
        bgr = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if bgr is None:
            raise RuntimeError(f"Cannot read image: {image_path}")

        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

        result = self.landmarker.detect(mp_image)

        if not result.face_blendshapes or not result.face_landmarks:
            return None

        blendshapes = result.face_blendshapes[0]
        landmarks = result.face_landmarks[0]

        ft_raw = self.extractor.transform(blendshapes).copy()
        raw52 = {cat.category_name: float(cat.score) for cat in blendshapes}

        return {
            "image": bgr,
            "landmarks": landmarks,
            "raw52": raw52,
            "ft_raw": ft_raw,
        }


# =========================
# 유틸
# =========================
def get_face_box(landmarks, frame):
    h, w = frame.shape[:2]
    xs = [lm.x for lm in landmarks]
    ys = [lm.y for lm in landmarks]

    x1 = int(min(xs) * w)
    y1 = int(min(ys) * h)
    x2 = int(max(xs) * w)
    y2 = int(max(ys) * h)

    bw = x2 - x1
    bh = y2 - y1

    pad_x = int(bw * 0.15)
    pad_y = int(bh * 0.20)

    x1 = max(0, x1 - pad_x)
    y1 = max(0, y1 - pad_y)
    x2 = min(w - 1, x2 + pad_x)
    y2 = min(h - 1, y2 + pad_y)

    return x1, y1, x2, y2


def draw_box_and_emoji(frame, box, renderer, class_index):
    x1, y1, x2, y2 = box

    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

    emoji_size = renderer.size
    emoji_x = (x1 + x2) // 2 - emoji_size // 2
    emoji_y = y1 - emoji_size - 10

    emoji_x = max(0, min(frame.shape[1] - emoji_size, emoji_x))
    if emoji_y < 0:
        emoji_y = y1 + 10

    renderer.draw(frame, class_index, x=emoji_x, y=emoji_y)


def save_json(path: Path, data: dict) -> None:
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def np_to_list(x: np.ndarray):
    return [float(v) for v in x.tolist()]


# =========================
# 사람 1명 처리
# =========================
def process_subject(subject_dir: Path,
                    analyzer: StaticImageFaceAnalyzer,
                    classifier: PrototypeClassifier,
                    renderer: EmojiPngRenderer,
                    csv_rows: list[dict]) -> None:
    image_files = sorted([p for p in subject_dir.iterdir() if p.suffix.lower() in IMAGE_EXTS])
    if not image_files:
        return

    subject_id = str(subject_dir.relative_to(DATASET_DIR))

    output_subject_dir = OUTPUT_DIR / subject_dir.relative_to(DATASET_DIR)
    output_subject_dir.mkdir(parents=True, exist_ok=True)

    # neutral 찾기
    neutral_path = None
    for p in image_files:
        if p.stem.lower() == "neutral":
            neutral_path = p
            break

    neutral_ft = np.zeros(NUM_FEATURES, dtype=np.float32)

    if neutral_path is not None:
        neutral_result = analyzer.analyze(neutral_path)
        if neutral_result is not None:
            neutral_ft = neutral_result["ft_raw"].copy()

    for image_path in image_files:
        result = analyzer.analyze(image_path)

        true_label = image_path.stem.lower()

        if result is None:
            row = {
                "subject_id": subject_id,
                "image_name": image_path.name,
                "true_label": true_label,
                "face_detected": 0,
                "predicted_emoji": "",
                "predicted_class": "",
                "second_emoji": "",
                "second_class": "",
                "D1": "",
                "D2": "",
                "margin": "",
            }
            csv_rows.append(row)
            continue

        frame = result["image"].copy()
        box = get_face_box(result["landmarks"], frame)

        ft_raw = result["ft_raw"]
        ft_corrected = np.clip(ft_raw - neutral_ft, 0.0, 1.0)

        pred = classifier.predict(ft_corrected)

        draw_box_and_emoji(frame, box, renderer, pred.index)

        cv2.putText(
            frame,
            f"{pred.emoji}  D1={pred.distance:.3f}  D2={pred.second_distance:.3f}  M={pred.margin:.3f}",
            (20, 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (255, 255, 255),
            2,
            cv2.LINE_AA
        )

        # 저장 파일명
        stem = image_path.stem
        annotated_path = output_subject_dir / f"{stem}_annotated.jpg"
        raw52_path = output_subject_dir / f"{stem}_raw52.npy"
        ft_raw_path = output_subject_dir / f"{stem}_ft_raw.npy"
        ft_corrected_path = output_subject_dir / f"{stem}_ft_corrected.npy"
        prototype_path = output_subject_dir / f"{stem}_prototype.npy"
        json_path = output_subject_dir / f"{stem}_result.json"

        # 저장
        cv2.imwrite(str(annotated_path), frame)
        np.save(raw52_path, np.array(list(result["raw52"].values()), dtype=np.float32))
        np.save(ft_raw_path, ft_raw)
        np.save(ft_corrected_path, ft_corrected)
        np.save(prototype_path, P[pred.index])

        save_json(json_path, {
            "subject_id": subject_id,
            "image_name": image_path.name,
            "true_label": true_label,
            "predicted_emoji": pred.emoji,
            "predicted_class": pred.index + 1,
            "second_emoji": pred.second_emoji,
            "D1": pred.distance,
            "D2": pred.second_distance,
            "margin": pred.margin,
            "raw52": result["raw52"],
            "ft_raw": np_to_list(ft_raw),
            "ft_corrected": np_to_list(ft_corrected),
            "prototype": np_to_list(P[pred.index]),
            "box": {
                "x1": box[0],
                "y1": box[1],
                "x2": box[2],
                "y2": box[3],
            }
        })

        row = {
            "subject_id": subject_id,
            "image_name": image_path.name,
            "true_label": true_label,
            "face_detected": 1,
            "predicted_emoji": pred.emoji,
            "predicted_class": pred.index + 1,
            "second_emoji": pred.second_emoji,
            "second_class": EMOJIS.index(pred.second_emoji) + 1,
            "D1": pred.distance,
            "D2": pred.second_distance,
            "margin": pred.margin,
        }

        # 28차원 feature를 csv 컬럼으로 저장
        for i, name in enumerate(FEATURE_NAMES):
            row[f"ft_raw_{name}"] = float(ft_raw[i])
            row[f"ft_corrected_{name}"] = float(ft_corrected[i])
            row[f"prototype_{name}"] = float(P[pred.index][i])

        # raw52도 저장
        for k, v in result["raw52"].items():
            row[f"raw52_{k}"] = float(v)

        csv_rows.append(row)


# =========================
# 전체 실행
# =========================
def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    analyzer = StaticImageFaceAnalyzer(MODEL_PATH)
    classifier = PrototypeClassifier(P)
    renderer = EmojiPngRenderer(directory="assets/emojis", size=120)

    csv_rows = []

    subject_dirs = sorted([p for p in DATASET_DIR.iterdir() if p.is_dir()])

    try:
        for subject_dir in subject_dirs:
            print(f"[processing] {subject_dir.name}")
            process_subject(subject_dir, analyzer, classifier, renderer, csv_rows)
    finally:
        analyzer.close()

    # CSV 저장
    if csv_rows:
        fieldnames = sorted({k for row in csv_rows for k in row.keys()})
        csv_path = OUTPUT_DIR / "summary.csv"

        with csv_path.open("w", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(csv_rows)

    print("[done]")
    print(f"results saved to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()