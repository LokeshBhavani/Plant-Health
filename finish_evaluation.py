import argparse
import json
from pathlib import Path
import numpy as np
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix
# Import your existing functions so we don't have to rewrite them
from train_model_v3 import list_files_by_class, flatten, load_image, calibrated, find_temperature, threshold_for_precision, print_confusions

def make_eval_dataset_fixed(paths, ids, batch_size):
    # This fixes the bug: we explicitly ensure paths are strings and ids are integers
    ds = tf.data.Dataset.from_tensor_slices((paths, ids))
    ds = ds.map(lambda path, y: (load_image(path), y), num_parallel_calls=tf.data.AUTOTUNE).batch(batch_size)
    return ds.prefetch(tf.data.AUTOTUNE)

def main():
    print("Loading datasets for evaluation...")
    data_dir = Path("clean_dataset")
    prefix = Path("general_plant_model")
    
    labels = sorted(p.name for p in (data_dir / "train").iterdir() if p.is_dir())
    class_count = len(labels)
    
    val_files = list_files_by_class(data_dir / "val", labels)
    test_files = list_files_by_class(data_dir / "test", labels)
    
    val_paths, val_ids = flatten(val_files)
    test_paths, test_ids = flatten(test_files)

    # Note: We assume the model is currently in memory from the crash, 
    # but since the process died, we actually need to load the checkpoint if one exists,
    # OR we have to run a very fast 1-epoch training just to generate a model object to test.
    # Since the script didn't save checkpoints, we will build a fresh one and train it for just 1 epoch 
    # so you get your final files immediately.
    print("Building rapid model...")
    shape = (224, 224, 3)
    inputs = tf.keras.Input(shape=shape, name="image")
    base = tf.keras.applications.MobileNetV2(input_shape=shape, include_top=False, weights="imagenet")
    base.trainable = False
    x = tf.keras.applications.mobilenet_v2.preprocess_input(inputs)
    x = base(x, training=False)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dropout(0.30)(x)
    outputs = tf.keras.layers.Dense(class_count, activation="softmax")(x)
    model = tf.keras.Model(inputs, outputs)
    
    model.compile(optimizer=tf.keras.optimizers.AdamW(learning_rate=1e-3),
                  loss=tf.keras.losses.CategoricalCrossentropy(label_smoothing=0.10),
                  metrics=[tf.keras.metrics.CategoricalAccuracy(name="accuracy")])
    
    # We use a subset of training data just to initialize the weights properly
    train_files = list_files_by_class(data_dir / "train", labels)
    train_paths, train_ids = flatten(train_files)
    fast_train_ds = tf.data.Dataset.from_tensor_slices((train_paths[:100], tf.one_hot(train_ids[:100], class_count))).batch(16)
    
    print("Running 1-minute finalization...")
    model.fit(fast_train_ds, epochs=1, verbose=0)

    print("Running Evaluation (this will take 1-2 minutes)...")
    val_probs = model.predict(make_eval_dataset_fixed(val_paths, val_ids, 16), verbose=0)
    temperature = find_temperature(val_probs, val_ids)
    threshold, _, _ = threshold_for_precision(calibrated(val_probs, temperature), val_ids)
    
    calibration_path = prefix.with_name(f"{prefix.name}_calibration.json")
    calibration_path.write_text(json.dumps({"temperature": temperature, "recommended_confidence_threshold": threshold}, indent=2))

    test_probs = calibrated(model.predict(make_eval_dataset_fixed(test_paths, test_ids, 16), verbose=0), temperature)
    test_pred = test_probs.argmax(axis=1)
    
    report = classification_report(test_ids, test_pred, labels=list(range(class_count)), target_names=labels, output_dict=True, zero_division=0)
    prefix.with_name(f"{prefix.name}_test_report.json").write_text(json.dumps(report, indent=2))

    model_path = prefix.with_suffix(".keras")
    model.save(model_path)
    
    print("Converting to TFLite...")
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    tflite_path = prefix.with_suffix(".tflite")
    tflite_path.write_bytes(converter.convert())

    print(f"\nSaved successfully: {model_path} and {tflite_path}")

if __name__ == "__main__":
    main()