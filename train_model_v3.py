"""train_model_v3.py - general plant leaf classifier built for real-camera use."""
from __future__ import annotations

import argparse
import csv
import json
import math
import random
from pathlib import Path

import numpy as np
import tensorflow as tf
from PIL import Image
from sklearn.metrics import classification_report, confusion_matrix

IMAGE_SIZE = (224, 224)
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}
AUTOTUNE = tf.data.AUTOTUNE


def short(name: str) -> str:
    return name


def list_files_by_class(root: Path, labels: list[str]) -> list[list[str]]:
    index = {name: i for i, name in enumerate(labels)}
    by_class: list[list[str]] = [[] for _ in labels]
    if not root.exists():
        return by_class
    for folder in sorted(p for p in root.iterdir() if p.is_dir()):
        if folder.name not in index:
            print(f"  [warning] {root.name}/{folder.name}: not one of the training classes, skipped")
            continue
        skipped = 0
        for path in sorted(folder.iterdir()):
            if not path.is_file():
                continue
            if path.suffix.lower() in IMAGE_EXTENSIONS:
                by_class[index[folder.name]].append(str(path))
            else:
                skipped += 1
        if skipped:
            print(f"  [warning] {folder}: {skipped} file(s) skipped")
    return by_class


def flatten(by_class: list[list[str]]) -> tuple[list[str], np.ndarray]:
    paths: list[str] = []
    ids: list[int] = []
    for class_id, files in enumerate(by_class):
        paths.extend(files)
        ids.extend([class_id] * len(files))
    return paths, np.array(ids, dtype=np.int32)


def load_image(path: tf.Tensor) -> tf.Tensor:
    image = tf.io.decode_image(tf.io.read_file(path), channels=3, expand_animations=False)
    image.set_shape([None, None, 3])
    shape = tf.shape(image)
    side = tf.minimum(shape[0], shape[1])
    image = tf.image.crop_to_bounding_box(image, (shape[0] - side) // 2, (shape[1] - side) // 2, side, side)
    image = tf.image.resize(image, IMAGE_SIZE, method="bilinear", antialias=True)
    image.set_shape((*IMAGE_SIZE, 3))
    return tf.cast(image, tf.float32)


def replace_background(images: tf.Tensor, probability: float) -> tf.Tensor:
    batch = tf.shape(images)[0]
    height, width = IMAGE_SIZE
    hsv = tf.image.rgb_to_hsv(images / 255.0)
    mask = tf.cast((hsv[..., 1:2] > 0.20) & (hsv[..., 2:3] > 0.10), tf.float32)
    mask = tf.nn.max_pool2d(mask, 11, 1, "SAME")
    mask = 1.0 - tf.nn.max_pool2d(1.0 - mask, 11, 1, "SAME")
    coverage = tf.reduce_mean(mask, axis=[1, 2, 3], keepdims=True)
    alpha = tf.nn.avg_pool2d(mask, 5, 1, "SAME")

    solid = tf.random.uniform([batch, 1, 1, 3], 0.0, 255.0)
    blobs = tf.image.resize(tf.random.uniform([batch, 5, 5, 3], 0.0, 255.0), (height, width), method="bicubic")
    mix = tf.random.uniform([batch, 1, 1, 1])
    background = tf.clip_by_value(solid * (1.0 - mix) + blobs * mix, 0.0, 255.0)

    swapped = images * alpha + background * (1.0 - alpha)
    use = (tf.random.uniform([batch, 1, 1, 1]) < probability) & (coverage > 0.12) & (coverage < 0.98)
    return tf.where(use, swapped, images)


def random_geometry(images: tf.Tensor) -> tf.Tensor:
    batch = tf.shape(images)[0]
    height, width = IMAGE_SIZE
    theta = tf.random.uniform([batch], -math.pi, math.pi)
    zoom = tf.random.uniform([batch], 0.80, 1.15)
    flip_x = tf.where(tf.random.uniform([batch]) < 0.5, -1.0, 1.0)
    flip_y = tf.where(tf.random.uniform([batch]) < 0.5, -1.0, 1.0)
    shift_x = tf.random.uniform([batch], -0.10, 0.10) * width
    shift_y = tf.random.uniform([batch], -0.10, 0.10) * height

    cos, sin = tf.cos(theta), tf.sin(theta)
    a0, a1 = zoom * cos * flip_x, -zoom * sin * flip_y
    b0, b1 = zoom * sin * flip_x, zoom * cos * flip_y
    cx, cy = width / 2.0, height / 2.0
    a2 = cx - a0 * cx - a1 * cy + shift_x
    b2 = cy - b0 * cx - b1 * cy + shift_y
    zeros = tf.zeros_like(a0)
    transforms = tf.stack([a0, a1, a2, b0, b1, b2, zeros, zeros], axis=1)
    return tf.raw_ops.ImageProjectiveTransformV3(
        images=images,
        transforms=transforms,
        output_shape=tf.constant([height, width], tf.int32),
        fill_value=tf.constant(0.0),
        interpolation="BILINEAR",
        fill_mode="REFLECT",
    )


def photometric(images: tf.Tensor) -> tf.Tensor:
    batch = tf.shape(images)[0]
    images = images * tf.random.uniform([batch, 1, 1, 3], 0.88, 1.12)
    images = images + tf.random.uniform([batch, 1, 1, 1], -35.0, 35.0)
    mean = tf.reduce_mean(images, axis=[1, 2, 3], keepdims=True)
    images = (images - mean) * tf.random.uniform([batch, 1, 1, 1], 0.75, 1.25) + mean

    hsv = tf.image.rgb_to_hsv(tf.clip_by_value(images, 0.0, 255.0) / 255.0)
    saturation = tf.clip_by_value(hsv[..., 1:2] * tf.random.uniform([batch, 1, 1, 1], 0.75, 1.25), 0.0, 1.0)
    images = tf.image.hsv_to_rgb(tf.concat([hsv[..., :1], saturation, hsv[..., 2:]], axis=-1)) * 255.0

    blurred = tf.nn.avg_pool2d(images, 5, 1, "SAME")
    use_blur = tf.cast(tf.random.uniform([batch, 1, 1, 1]) < 0.25, tf.float32)
    images = use_blur * blurred + (1.0 - use_blur) * images

    noise = tf.random.normal(tf.shape(images)) * tf.random.uniform([batch, 1, 1, 1], 0.0, 8.0)
    return tf.clip_by_value(images + noise, 0.0, 255.0)


def augment(images: tf.Tensor, background_probability: float) -> tf.Tensor:
    images = replace_background(images, background_probability)
    images = random_geometry(images)
    return photometric(images)


def class_dataset(files: list[str], class_id: int, seed: int) -> tf.data.Dataset:
    ds = tf.data.Dataset.from_tensor_slices(files)
    ds = ds.shuffle(len(files), seed=seed, reshuffle_each_iteration=True).repeat()
    return ds.map(lambda path: (load_image(path), tf.constant(class_id, tf.int32)), num_parallel_calls=AUTOTUNE)


def make_train_dataset(by_class, batch_size, power, background_probability, seed):
    counts = np.array([len(files) for files in by_class], dtype=np.float64)
    probabilities = counts ** power
    probabilities /= probabilities.sum()
    class_count = len(by_class)
    streams = [class_dataset(files, i, seed + i) for i, files in enumerate(by_class)]
    mixed = tf.data.Dataset.sample_from_datasets(streams, weights=probabilities.tolist(), seed=seed)
    mixed = mixed.batch(batch_size)
    mixed = mixed.map(
        lambda images, ids: (augment(images, background_probability), tf.one_hot(ids, class_count)),
        num_parallel_calls=AUTOTUNE,
    )
    return mixed.prefetch(AUTOTUNE), probabilities


def make_eval_dataset(paths, ids, batch_size, class_count=None):
    ds = tf.data.Dataset.from_tensor_slices((paths, ids))
    ds = ds.map(lambda path, y: (load_image(path), y), num_parallel_calls=AUTOTUNE).batch(batch_size)
    if class_count is not None:
        ds = ds.map(lambda x, y: (x, tf.one_hot(y, class_count)))
    return ds.prefetch(AUTOTUNE)


def build_model(class_count: int, backbone: str, weights: str | None):
    shape = (*IMAGE_SIZE, 3)
    inputs = tf.keras.Input(shape=shape, name="image")
    if backbone == "mobilenetv2":
        base = tf.keras.applications.MobileNetV2(input_shape=shape, include_top=False, weights=weights)
        x = tf.keras.applications.mobilenet_v2.preprocess_input(inputs)
    elif backbone == "mobilenetv3large":
        base = tf.keras.applications.MobileNetV3Large(
            input_shape=shape, include_top=False, weights=weights, include_preprocessing=True
        )
        x = inputs
    elif backbone == "efficientnetv2b0":
        base = tf.keras.applications.EfficientNetV2B0(
            input_shape=shape, include_top=False, weights=weights, include_preprocessing=True
        )
        x = inputs
    else:
        raise ValueError(f"Unknown backbone: {backbone}")
    base.trainable = False
    x = base(x, training=False)
    x = tf.keras.layers.GlobalAveragePooling2D(name="pool")(x)
    x = tf.keras.layers.Dropout(0.30, name="dropout")(x)
    outputs = tf.keras.layers.Dense(class_count, activation="softmax", name="disease")(x)
    return tf.keras.Model(inputs, outputs, name=f"plant_{backbone}"), base


def compile_model(model: tf.keras.Model, learning_rate: float) -> None:
    model.compile(
        optimizer=tf.keras.optimizers.AdamW(learning_rate=learning_rate, weight_decay=1e-4),
        loss=tf.keras.losses.CategoricalCrossentropy(label_smoothing=0.10),
        metrics=[tf.keras.metrics.CategoricalAccuracy(name="accuracy")],
    )


def callbacks(min_lr: float, ckpt_path: str):
    return [
        tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=4, restore_best_weights=True),
        tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.35, patience=2, min_lr=min_lr),
        tf.keras.callbacks.ModelCheckpoint(filepath=ckpt_path, monitor="val_loss", save_best_only=True),
    ]


def calibrated(probabilities: np.ndarray, temperature: float) -> np.ndarray:
    logits = np.log(np.clip(probabilities, 1e-8, 1.0)) / temperature
    logits -= logits.max(axis=1, keepdims=True)
    scaled = np.exp(logits)
    return scaled / scaled.sum(axis=1, keepdims=True)


def find_temperature(probabilities: np.ndarray, labels: np.ndarray) -> float:
    rows = np.arange(len(labels))
    best_t, best_loss = 1.0, float("inf")
    for t in np.linspace(0.5, 3.0, 101):
        loss = float(-np.mean(np.log(np.clip(calibrated(probabilities, float(t))[rows, labels], 1e-8, 1.0))))
        if loss < best_loss:
            best_t, best_loss = float(t), loss
    return best_t


def threshold_for_precision(probabilities: np.ndarray, labels: np.ndarray, target: float = 0.90):
    correct = probabilities.argmax(axis=1) == labels
    confidence = probabilities.max(axis=1)
    best = (0.90, 0.0, 0.0)
    for threshold in np.linspace(0.50, 0.98, 49):
        accepted = confidence >= threshold
        if not accepted.any():
            continue
        precision, coverage = float(correct[accepted].mean()), float(accepted.mean())
        if precision >= target and coverage > best[2]:
            best = (float(threshold), precision, coverage)
    return best


def print_confusions(true_ids, pred_ids, labels, top=10) -> np.ndarray:
    cm = confusion_matrix(true_ids, pred_ids, labels=list(range(len(labels))))
    pairs = sorted(
        ((int(cm[i, j]), labels[i], labels[j]) for i in range(len(labels)) for j in range(len(labels)) if i != j and cm[i, j]),
        reverse=True,
    )[:top]
    if pairs:
        print("Most common mistakes (true class -> predicted class: count):")
        for count, true_name, pred_name in pairs:
            print(f"  {true_name:45s} -> {pred_name:45s} {count}")
    else:
        print("No mistakes.")
    return cm


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("clean_dataset"))
    parser.add_argument("--out", type=Path, default=Path("general_plant_model"))
    parser.add_argument("--backbone", choices=["mobilenetv2", "mobilenetv3large", "efficientnetv2b0"], default="mobilenetv2")
    parser.add_argument("--weights", choices=["imagenet", "none"], default="imagenet")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--epochs-head", type=int, default=10)
    parser.add_argument("--epochs-finetune", type=int, default=12)
    parser.add_argument("--unfreeze-layers", type=int, default=60)
    parser.add_argument("--head-lr", type=float, default=1e-3)
    parser.add_argument("--finetune-lr", type=float, default=2e-5)
    parser.add_argument("--sampling-power", type=float, default=0.5)
    parser.add_argument("--bg-prob", type=float, default=0.40)
    parser.add_argument("--min-threshold", type=float, default=0.70)
    args = parser.parse_args()

    tf.keras.utils.set_random_seed(42)
    train_root, val_root, test_root = args.data / "train", args.data / "val", args.data / "test"
    for directory in (train_root, val_root):
        if not directory.is_dir():
            raise FileNotFoundError(f"Missing split folder: {directory}")

    labels = sorted(p.name for p in train_root.iterdir() if p.is_dir())
    if not labels:
        raise ValueError(f"No class folders in {train_root}")
    class_count = len(labels)
    prefix = args.out.with_suffix("")
    prefix.parent.mkdir(parents=True, exist_ok=True)

    train_files = list_files_by_class(train_root, labels)
    val_files = list_files_by_class(val_root, labels)
    test_files = list_files_by_class(test_root, labels)

    train_ds, probabilities = make_train_dataset(train_files, args.batch_size, args.sampling_power, args.bg_prob, seed=42)
    total_train = sum(len(f) for f in train_files)
    steps_per_epoch = math.ceil(total_train / args.batch_size)

    val_paths, val_ids = flatten(val_files)
    test_paths, test_ids = flatten(test_files)
    val_ds = make_eval_dataset(val_paths, val_ids, args.batch_size, class_count)

    label_path = prefix.with_name(f"{prefix.name}_labels.json")
    label_path.write_text(json.dumps(labels, indent=2), encoding="utf-8")

    ckpt_path = str(prefix.with_suffix(".keras"))

    print(f"\n--- Loading Saved Phase 1 Model from {ckpt_path} ---")
    model = tf.keras.models.load_model(ckpt_path)
    base = next(layer for layer in model.layers if isinstance(layer, tf.keras.Model))

    print("\n--- PHASE 2: Fine-Tuning ---")
    base.trainable = True
    for layer in base.layers[: -args.unfreeze_layers]:
        layer.trainable = False
    for layer in base.layers:
        if isinstance(layer, tf.keras.layers.BatchNormalization):
            layer.trainable = False
    compile_model(model, args.finetune_lr)
    model.fit(train_ds, validation_data=val_ds, epochs=args.epochs_finetune, steps_per_epoch=steps_per_epoch, callbacks=callbacks(1e-7, ckpt_path))

    # FINALIZATION
    print("\n--- Calculating Calibrations ---")
    val_probs = model.predict(make_eval_dataset(val_paths, val_ids, args.batch_size), verbose=0)
    temperature = find_temperature(val_probs, val_ids)
    threshold, precision, coverage = threshold_for_precision(calibrated(val_probs, temperature), val_ids)
    threshold = max(threshold, args.min_threshold)
    calibration_path = prefix.with_name(f"{prefix.name}_calibration.json")
    calibration_path.write_text(
        json.dumps({"temperature": temperature, "recommended_confidence_threshold": threshold}, indent=2),
        encoding="utf-8",
    )

    # Safely check if test folder actually has images before running
    if len(test_paths) > 0:
        print("\n--- Running Test Evaluation ---")
        test_probs = calibrated(model.predict(make_eval_dataset(test_paths, test_ids, args.batch_size), verbose=0), temperature)
        test_pred = test_probs.argmax(axis=1)
        cm = print_confusions(test_ids, test_pred, labels)
        report = classification_report(test_ids, test_pred, labels=list(range(class_count)), target_names=labels, output_dict=True, zero_division=0)
        prefix.with_name(f"{prefix.name}_test_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    else:
        print("\n[!] Skipping Test Evaluation: The 'test' folder is completely empty.")

    # Convert to TFLite
    print("\n--- Converting to TFLite ---")
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    tflite_bytes = converter.convert()
    tflite_path = prefix.with_suffix(".tflite")
    tflite_path.write_bytes(tflite_bytes)

    print(f"\nSaved successfully: {ckpt_path} and {tflite_path}")


if __name__ == "__main__":
    main()
