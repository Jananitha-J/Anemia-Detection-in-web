from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import tensorflow as tf


# ==========================================================================
# CONFIG
# ==========================================================================
BASE_DIR      = Path(r"C:\Users\CRESCENT DEV\Desktop\Anemia-Detection")
DATASET_CLEAN = BASE_DIR / "dataset_clean"
MANIFEST_DIR  = DATASET_CLEAN / "manifests"
FUSION_DIR    = DATASET_CLEAN / "fusion_pairs"
SAVED_MODELS  = BASE_DIR / "saved_models"
ARTIFACTS     = BASE_DIR / "training_artifacts"
REPORT_DIR    = BASE_DIR / "reports"

IMG_SIZE    = 224
BATCH_SIZE  = 32
SEED        = 42
CLASS_NAMES = ["Normal", "Anemic"]
AUTOTUNE    = tf.data.AUTOTUNE
CLASS_WEIGHT_CAP = 10.0

REGIONS_ALL = ["Fingernails", "Palm", "Eyes"]


# ==========================================================================
# REPRODUCIBILITY
# ==========================================================================
def set_seeds(seed: int = SEED):
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


# ==========================================================================
# DATA PIPELINE
# ==========================================================================
def _decode(path: tf.Tensor) -> tf.Tensor:
    img = tf.io.read_file(path)
    img = tf.image.decode_png(img, channels=3)
    img = tf.image.convert_image_dtype(img, tf.float32)     # [0, 1]
    img = tf.image.resize(img, (IMG_SIZE, IMG_SIZE))
    return img


def _build_augmenter() -> tf.keras.Sequential:
    from tensorflow.keras import layers
    return tf.keras.Sequential([
        layers.RandomFlip("horizontal"),
        layers.RandomRotation(0.05),
        layers.RandomZoom(0.08),
        layers.RandomBrightness(0.10),
        layers.RandomContrast(0.10),
    ], name="augment")


def make_dataset(df: pd.DataFrame, use_age: bool,
                 training: bool = False,
                 batch_size: int = BATCH_SIZE,
                 augment: bool = True) -> tf.data.Dataset:
    """
    Decode to [0, 1], optionally augment, then scale to [0, 255]
    for EfficientNetB0.
    """
    paths  = df["image_path"].values
    labels = df["label_encoded"].values.astype("int32")

    if use_age:
        ages  = (df["age"].fillna(0.0).values.astype("float32")) / 100.0
        masks = df["age_available"].values.astype("float32")

        ds = tf.data.Dataset.from_tensor_slices((paths, labels, ages, masks))

        def _load(path, label, age, mask):
            return (_decode(path), age, mask), label
        ds = ds.map(_load, num_parallel_calls=AUTOTUNE)

        if training and augment:
            aug = _build_augmenter()

            def _aug(inputs, y):
                img, age, mask = inputs
                img = aug(img, training=True)
                img = tf.clip_by_value(img, 0.0, 1.0) * 255.0     # [0, 255]
                return (img, age, mask), y
            ds = ds.map(_aug, num_parallel_calls=AUTOTUNE)
        else:
            def _scale(inputs, y):
                img, age, mask = inputs
                return (img * 255.0, age, mask), y
            ds = ds.map(_scale, num_parallel_calls=AUTOTUNE)

    else:
        ds = tf.data.Dataset.from_tensor_slices((paths, labels))

        def _load(path, label):
            return _decode(path), label
        ds = ds.map(_load, num_parallel_calls=AUTOTUNE)

        if training and augment:
            aug = _build_augmenter()

            def _aug(img, y):
                img = aug(img, training=True)
                img = tf.clip_by_value(img, 0.0, 1.0) * 255.0
                return img, y
            ds = ds.map(_aug, num_parallel_calls=AUTOTUNE)
        else:
            def _scale(img, y):
                return img * 255.0, y
            ds = ds.map(_scale, num_parallel_calls=AUTOTUNE)

    if training:
        ds = ds.shuffle(1024, seed=SEED, reshuffle_each_iteration=True)
    return ds.batch(batch_size).prefetch(AUTOTUNE)


def load_split(region: str):
    train = pd.read_csv(MANIFEST_DIR / "train.csv")
    val   = pd.read_csv(MANIFEST_DIR / "val.csv")
    test  = pd.read_csv(MANIFEST_DIR / "test.csv")
    return (
        train[train["region"] == region].reset_index(drop=True),
        val[val["region"] == region].reset_index(drop=True),
        test[test["region"] == region].reset_index(drop=True),
    )


def load_class_weights(region: str):
    p = MANIFEST_DIR / "class_weights.csv"
    if not p.exists():
        return None
    df = pd.read_csv(p)
    df = df[df["region"] == region]
    if df.empty:
        return None
    w = {int(r["label_encoded"]): float(r["class_weight"]) for _, r in df.iterrows()}
    return {k: min(v, CLASS_WEIGHT_CAP) for k, v in w.items()}


def load_age_available(region: str) -> bool:
    p = MANIFEST_DIR / "age_status.csv"
    if not p.exists():
        return False
    df = pd.read_csv(p)
    row = df[df["region"] == region]
    if row.empty:
        return False
    return int(row.iloc[0]["images_with_age"]) > 0


# ==========================================================================
# SANITY CHECK
# ==========================================================================
def sanity_check_batch(ds: tf.data.Dataset, use_age: bool):
    print("  sanity check (image statistics):")
    for batch in ds.take(1):
        inputs, y = batch
        img = inputs[0] if use_age else inputs
        img_min  = float(tf.reduce_min(img))
        img_max  = float(tf.reduce_max(img))
        img_mean = float(tf.reduce_mean(img))
        print(f"    image tensor      : shape={img.shape}  dtype={img.dtype}")
        print(f"    pixel range       : min={img_min:.2f}  max={img_max:.2f}  "
              f"mean={img_mean:.2f}")
        print(f"    labels in batch   : {y.numpy().tolist()}")
        if img_max < 2.0:
            print("    [ERROR] pixel range is [0, 1]. EfficientNetB0 needs [0, 255].")
            print("            This batch will collapse gradients. Fix make_dataset().")
        elif 50 < img_max < 260 and 40 < img_mean < 210:
            print("    [OK] pixel range looks correct for EfficientNetB0.")
        else:
            print(f"    [WARN] unusual pixel range for EfficientNetB0.")