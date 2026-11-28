from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import tensorflow as tf
from tensorflow.keras import layers, Model, callbacks, optimizers
from tensorflow.keras.applications import EfficientNetB0

from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, roc_auc_score, roc_curve,
)


# ==========================================================================
# CONFIG
# ==========================================================================
BASE_DIR      = Path(r"CD:\Anemia detection\Anemia-Detection")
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
# DATA PIPELINE  (images decoded to [0, 1], scaled to [0, 255] before model)
# ==========================================================================
def _decode(path: tf.Tensor) -> tf.Tensor:
    img = tf.io.read_file(path)
    img = tf.image.decode_png(img, channels=3)
    img = tf.image.convert_image_dtype(img, tf.float32)     # [0, 1]
    img = tf.image.resize(img, (IMG_SIZE, IMG_SIZE))
    return img


def _build_augmenter() -> tf.keras.Sequential:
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
    Images are decoded to [0, 1], augmented if training, then scaled
    to [0, 255] because EfficientNetB0 expects [0, 255].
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
    # Cap to avoid catastrophic overfitting on tiny classes (Fingernails Normal).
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


# ==========================================================================
# MODEL BUILDERS
# ==========================================================================
def build_region_model(use_age: bool) -> tuple[Model, Model]:
    img_input = layers.Input(shape=(IMG_SIZE, IMG_SIZE, 3), name="image")

    base = EfficientNetB0(
        include_top=False, weights="imagenet",
        input_tensor=img_input, name="efficientnetb0",
    )
    base.trainable = False

    x = base.output
    x = layers.GlobalAveragePooling2D(name="gap")(x)
    x = layers.Dropout(0.4, name="drop1")(x)
    x = layers.Dense(256, activation="relu", name="fc_256")(x)
    x = layers.Dropout(0.4, name="drop2")(x)

    inputs = [img_input]
    if use_age:
        age_in   = layers.Input(shape=(1,), name="age")
        age_mask = layers.Input(shape=(1,), name="age_mask")
        a = layers.Dense(16, activation="relu", name="age_fc")(age_in)
        a = layers.Multiply(name="age_masked")([a, age_mask])
        x = layers.Concatenate(name="concat_age")([x, a])
        inputs = [img_input, age_in, age_mask]

    x   = layers.Dense(128, activation="relu", name="fc_128")(x)
    x   = layers.Dropout(0.3, name="drop3")(x)
    out = layers.Dense(len(CLASS_NAMES), activation="softmax", name="output")(x)

    return Model(inputs=inputs, outputs=out, name="region_model"), base


def compile_model(model: Model, lr: float):
    model.compile(
        optimizer=optimizers.Adam(learning_rate=lr),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )


# ==========================================================================
# METRICS
# ==========================================================================
def compute_metrics(y_true, y_prob) -> dict:
    y_pred = np.argmax(y_prob, axis=1)
    acc    = accuracy_score(y_true, y_pred)
    prec   = precision_score(y_true, y_pred, pos_label=1, zero_division=0)
    rec    = recall_score(y_true, y_pred, pos_label=1, zero_division=0)
    f1     = f1_score(y_true, y_pred, pos_label=1, zero_division=0)

    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel() if cm.shape == (2, 2) else (0, 0, 0, 0)
    sens = tp / (tp + fn) if (tp + fn) else 0.0
    spec = tn / (tn + fp) if (tn + fp) else 0.0

    auc = None
    if len(np.unique(y_true)) == 2:
        try:
            auc = float(roc_auc_score(y_true, y_prob[:, 1]))
        except ValueError:
            auc = None

    pred_dist = np.bincount(y_pred, minlength=2).tolist()

    return {
        "accuracy":     float(acc),
        "precision":    float(prec),
        "recall":       float(rec),
        "sensitivity":  float(sens),
        "specificity":  float(spec),
        "f1_score":     float(f1),
        "roc_auc":      auc,
        "confusion_matrix": cm.tolist(),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
        "predicted_distribution": pred_dist,
        "n_test": int(len(y_true)),
    }


def evaluate(model: Model, ds, y_true) -> tuple[dict, np.ndarray]:
    y_prob = model.predict(ds, verbose=0)
    m = compute_metrics(y_true, y_prob)
    print(f"    predicted Normal: {m['predicted_distribution'][0]}   "
          f"Anemic: {m['predicted_distribution'][1]}")
    if m["roc_auc"] is not None and m["roc_auc"] < 0.55:
        print(f"    [WARN] AUC = {m['roc_auc']:.3f} (< 0.55).")
        print("           Model is close to random. Check preprocessing / input scale.")
    return m, y_prob


# ==========================================================================
# PLOTS
# ==========================================================================
def plot_history(hist1, hist2, region: str, out_path: Path):
    fig, axes = plt.subplots(1, 2, figsize=(13, 4))
    ep1 = list(range(1, len(hist1.history["loss"]) + 1))
    axes[0].plot(ep1, hist1.history["loss"],     label="train")
    axes[0].plot(ep1, hist1.history["val_loss"], label="val")
    axes[1].plot(ep1, hist1.history["accuracy"],     label="train")
    axes[1].plot(ep1, hist1.history["val_accuracy"], label="val")

    if hist2 is not None:
        off = len(ep1)
        ep2 = list(range(off + 1, off + 1 + len(hist2.history["loss"])))
        axes[0].plot(ep2, hist2.history["loss"],         "--", label="ft train")
        axes[0].plot(ep2, hist2.history["val_loss"],     "--", label="ft val")
        axes[1].plot(ep2, hist2.history["accuracy"],     "--", label="ft train")
        axes[1].plot(ep2, hist2.history["val_accuracy"], "--", label="ft val")
        axes[0].axvline(off, color="gray", ls=":")
        axes[1].axvline(off, color="gray", ls=":")

    axes[0].set_title(f"{region} — Loss");     axes[0].set_xlabel("epoch")
    axes[1].set_title(f"{region} — Accuracy"); axes[1].set_xlabel("epoch")
    for ax in axes:
        ax.legend(); ax.grid(alpha=0.3)
    plt.tight_layout(); plt.savefig(out_path, dpi=120, bbox_inches="tight"); plt.close()


def save_history_csv(hist1, hist2, region: str, out_path: Path):
    rows = []
    if hist1 is not None:
        for i, (loss, acc, vloss, vacc) in enumerate(zip(
                hist1.history["loss"], hist1.history["accuracy"],
                hist1.history["val_loss"], hist1.history["val_accuracy"]), 1):
            rows.append({"stage": "head", "epoch": i,
                         "train_loss": loss, "train_acc": acc,
                         "val_loss": vloss, "val_acc": vacc})
    if hist2 is not None:
        off = len(hist1.history["loss"]) if hist1 else 0
        for i, (loss, acc, vloss, vacc) in enumerate(zip(
                hist2.history["loss"], hist2.history["accuracy"],
                hist2.history["val_loss"], hist2.history["val_accuracy"]), 1):
            rows.append({"stage": "finetune", "epoch": off + i,
                         "train_loss": loss, "train_acc": acc,
                         "val_loss": vloss, "val_acc": vacc})
    pd.DataFrame(rows).to_csv(out_path, index=False)


def plot_confusion(cm, region: str, out_path: Path):
    plt.figure(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES)
    plt.xlabel("Predicted"); plt.ylabel("Actual")
    plt.title(f"{region} — Confusion Matrix")
    plt.tight_layout(); plt.savefig(out_path, dpi=120, bbox_inches="tight"); plt.close()


def plot_roc(y_true, y_prob, region: str, out_path: Path):
    if len(np.unique(y_true)) < 2:
        return
    fpr, tpr, _ = roc_curve(y_true, y_prob[:, 1])
    auc = roc_auc_score(y_true, y_prob[:, 1])
    plt.figure(figsize=(5, 4))
    plt.plot(fpr, tpr, label=f"AUC = {auc:.3f}")
    plt.plot([0, 1], [0, 1], "k--", alpha=0.4)
    plt.xlabel("False Positive Rate"); plt.ylabel("True Positive Rate")
    plt.title(f"{region} — ROC"); plt.legend(); plt.grid(alpha=0.3)
    plt.tight_layout(); plt.savefig(out_path, dpi=120, bbox_inches="tight"); plt.close()


# ==========================================================================
# GRAD-CAM
# ==========================================================================
def _find_last_conv(base: Model):
    for layer in reversed(base.layers):
        try:
            if len(layer.output.shape) == 4:
                return layer
        except AttributeError:
            continue
    return None


def make_gradcam_heatmap(model: Model, base: Model, img_255: np.ndarray,
                         age: float, mask: float, use_age: bool) -> np.ndarray:
    """img_255 must be in [0, 255] (same scale the model was trained on)."""
    target = _find_last_conv(base)
    if target is None:
        raise RuntimeError("no conv layer found for Grad-CAM")

    grad_model = Model(inputs=model.inputs,
                       outputs=[target.output, model.output])

    if use_age:
        inputs = [img_255,
                  np.array([[float(age)]],  dtype="float32"),
                  np.array([[float(mask)]], dtype="float32")]
    else:
        inputs = img_255

    with tf.GradientTape() as tape:
        conv_out, preds = grad_model(inputs)
        cls  = tf.argmax(preds[0])
        loss = preds[:, cls]

    grads  = tape.gradient(loss, conv_out)
    pooled = tf.reduce_mean(grads, axis=(0, 1, 2))
    conv   = conv_out[0]
    heatmap = tf.squeeze(conv @ pooled[..., tf.newaxis])
    heatmap = tf.maximum(heatmap, 0)
    mx = tf.math.reduce_max(heatmap)
    if float(mx) < 1e-6:
        # Safeguard: signal too weak -> use mean activation instead.
        heatmap = tf.reduce_mean(conv, axis=-1)
        heatmap = tf.maximum(heatmap, 0)
        mx = tf.math.reduce_max(heatmap) + 1e-8
    heatmap = heatmap / mx
    return np.nan_to_num(heatmap.numpy(), nan=0.0, posinf=1.0, neginf=0.0)


def plot_gradcam_samples(model: Model, base: Model, test_df: pd.DataFrame,
                         use_age: bool, region: str, out_path: Path, n: int = 6):
    n = min(n, len(test_df))
    if n == 0:
        return
    samples = test_df.sample(n=n, random_state=SEED).reset_index(drop=True)

    # 3 columns per sample: original | heatmap | overlay
    fig, axes = plt.subplots(n, 3, figsize=(12, 4 * n))
    if n == 1:
        axes = np.expand_dims(axes, 0)

    for i, (_, row) in enumerate(samples.iterrows()):
        try:
            # Load at [0, 1] for display, then scale to [0, 255] for the model.
            img = tf.io.read_file(row["image_path"])
            img = tf.image.decode_png(img, channels=3)
            img = tf.image.convert_image_dtype(img, tf.float32)          # [0, 1]
            img = tf.image.resize(img, (IMG_SIZE, IMG_SIZE)).numpy()     # [0, 1]
            img_255 = np.expand_dims(img * 255.0, 0)                     # [0, 255]

            age  = float(row["age"]) if use_age and pd.notna(row["age"]) else 0.0
            mask = float(row["age_available"]) if use_age else 0.0

            pred = model.predict((img_255,
                                  np.array([[age/100.0]],  dtype="float32"),
                                  np.array([[mask]],       dtype="float32"))
                                 if use_age else img_255,
                                 verbose=0)
            pred_idx   = int(np.argmax(pred[0]))
            pred_label = CLASS_NAMES[pred_idx]
            pred_conf  = float(pred[0][pred_idx])

            hm = make_gradcam_heatmap(model, base, img_255, age/100.0, mask, use_age)

            title = (f"true: {CLASS_NAMES[int(row['label_encoded'])]}  |  "
                     f"pred: {pred_label} ({pred_conf:.2f})")

            # original
            axes[i, 0].imshow(img)
            axes[i, 0].set_title(f"{title}\nOriginal", fontsize=9)
            axes[i, 0].axis("off")

            # heatmap
            im = axes[i, 1].imshow(hm, cmap="jet", vmin=0, vmax=1)
            axes[i, 1].set_title("Grad-CAM heatmap", fontsize=9)
            axes[i, 1].axis("off")
            plt.colorbar(im, ax=axes[i, 1], fraction=0.046, pad=0.04)

            # overlay
            axes[i, 2].imshow(img)
            axes[i, 2].imshow(hm, cmap="jet", alpha=0.45, vmin=0, vmax=1)
            axes[i, 2].set_title("Overlay", fontsize=9)
            axes[i, 2].axis("off")
        except Exception as e:
            for j in range(3):
                axes[i, j].axis("off")
            axes[i, 0].set_title(f"err: {e}", fontsize=8)

    plt.suptitle(f"{region} — Grad-CAM (test samples)", fontsize=12, y=1.005)
    plt.tight_layout()
    plt.savefig(out_path, dpi=120, bbox_inches="tight")
    plt.close()


# ==========================================================================
# TRAIN ONE REGION
# ==========================================================================
def train_region(region: str, args) -> dict | None:
    tf.keras.backend.clear_session()
    print(f"\n{'=' * 70}\nTRAINING: {region}\n{'=' * 70}")

    train_df, val_df, test_df = load_split(region)
    if len(train_df) == 0:
        print(f"[skip] {region}: no training rows")
        return None

    print(f"  train={len(train_df)}  val={len(val_df)}  test={len(test_df)}")
    print(f"  train label counts: {train_df['label'].value_counts().to_dict()}")
    print(f"  test  label counts: {test_df['label'].value_counts().to_dict()}")

    use_age = load_age_available(region) and not args.no_age
    print(f"  age available       : {use_age}")

    class_weight = load_class_weights(region)
    print(f"  class weights       : {class_weight}")

    train_ds = make_dataset(train_df, use_age, training=True)
    val_ds   = make_dataset(val_df,   use_age, training=False, augment=False)
    test_ds  = make_dataset(test_df,  use_age, training=False, augment=False)
    y_test   = test_df["label_encoded"].values.astype("int32")

    sanity_check_batch(train_ds, use_age)

    model, base_model = build_region_model(use_age)
    if args.verbose:
        model.summary()

    # ---------- Stage 1 ----------
    compile_model(model, args.lr_stage1)
    cbs = [
        callbacks.EarlyStopping(monitor="val_loss", patience=6,
                                restore_best_weights=True),
        callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5,
                                    patience=3, min_lr=1e-7),
    ]
    print(f"[{region}] stage 1 — head training ({args.epochs_stage1} epochs max)")
    h1 = model.fit(train_ds, validation_data=val_ds,
                   epochs=args.epochs_stage1, class_weight=class_weight,
                   callbacks=cbs, verbose=2 if not args.quiet else 0)

    # ---------- Stage 2 ----------
    h2 = None
    min_class = int(train_df["label"].value_counts().min()) if len(train_df) else 0
    do_finetune = (not args.no_finetune) and min_class >= 100
    if do_finetune:
        print(f"[{region}] stage 2 — fine-tune (min class count = {min_class})")
        base_model.trainable = True
        for layer in base_model.layers[:-30]:
            layer.trainable = False
        compile_model(model, args.lr_stage2)
        h2 = model.fit(train_ds, validation_data=val_ds,
                       epochs=args.epochs_stage2, class_weight=class_weight,
                       callbacks=cbs, verbose=2 if not args.quiet else 0)
    else:
        print(f"[{region}] skipping fine-tune (min class count = {min_class} < 100)")

    # ---------- Evaluate ----------
    print(f"[{region}] evaluating on test set")
    metrics, y_prob = evaluate(model, test_ds, y_test)
    metrics["region"] = region
    metrics["use_age"] = use_age
    metrics["epochs_stage1"] = int(len(h1.history["loss"]))
    metrics["epochs_stage2"] = int(len(h2.history["loss"])) if h2 else 0
    print(f"[{region}] TEST  "
          f"acc={metrics['accuracy']:.3f}  prec={metrics['precision']:.3f}  "
          f"rec={metrics['recall']:.3f}  f1={metrics['f1_score']:.3f}  "
          f"spec={metrics['specificity']:.3f}  auc={metrics['roc_auc']}")

    # ---------- Save ----------
    SAVED_MODELS.mkdir(parents=True, exist_ok=True)
    ARTIFACTS.mkdir(parents=True, exist_ok=True)

    model_path = SAVED_MODELS / f"{region.lower()}_model.keras"
    model.save(model_path)
    print(f"[save] {model_path}")

    plot_history(h1, h2, region, ARTIFACTS / f"history_{region.lower()}.png")
    save_history_csv(h1, h2, region, ARTIFACTS / f"history_{region.lower()}.csv")
    plot_confusion(np.array(metrics["confusion_matrix"]), region,
                   ARTIFACTS / f"confusion_{region.lower()}.png")
    plot_roc(y_test, y_prob, region,
             ARTIFACTS / f"roc_{region.lower()}.png")

    try:
        plot_gradcam_samples(model, base_model, test_df, use_age, region,
                             ARTIFACTS / f"gradcam_{region.lower()}.png")
    except Exception as e:
        print(f"[gradcam] {region} failed: {e}")

    with open(ARTIFACTS / f"metrics_{region.lower()}.json", "w") as f:
        json.dump(metrics, f, indent=2)

    return metrics


# ==========================================================================
# REPORT
# ==========================================================================
def write_training_report(results: list[dict]):
    lines = [f"Generated: {datetime.now():%Y-%m-%d %H:%M:%S}", ""]
    lines.append("=" * 70)
    lines.append("PER-REGION RESULTS")
    lines.append("=" * 70)
    for m in results:
        if m is None:
            continue
        lines.append(f"\n--- {m['region']} (n_test={m['n_test']}) ---")
        lines.append(f"  accuracy           : {m['accuracy']:.4f}")
        lines.append(f"  precision (Anemic) : {m['precision']:.4f}")
        lines.append(f"  recall             : {m['recall']:.4f}")
        lines.append(f"  sensitivity        : {m['sensitivity']:.4f}")
        lines.append(f"  specificity        : {m['specificity']:.4f}")
        lines.append(f"  f1_score (Anemic)  : {m['f1_score']:.4f}")
        lines.append(f"  roc_auc            : {m['roc_auc']}")
        lines.append(f"  confusion matrix   : {m['confusion_matrix']}")
        lines.append(f"  predicted dist.    : {m['predicted_distribution']}")
        lines.append(f"  used age branch    : {m.get('use_age', False)}")

    if results:
        df = pd.DataFrame([{
            "region": r["region"], "accuracy": r["accuracy"],
            "precision": r["precision"], "recall": r["recall"],
            "sensitivity": r["sensitivity"], "specificity": r["specificity"],
            "f1_score": r["f1_score"], "roc_auc": r["roc_auc"],
            "n_test": r["n_test"], "use_age": r.get("use_age", False),
        } for r in results if r])
        df.to_csv(ARTIFACTS / "metrics_summary.csv", index=False)
        lines.append("")
        lines.append("Summary saved at training_artifacts/metrics_summary.csv")

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    (REPORT_DIR / "10_TRAINING_REPORT.txt").write_text(
        "\n".join(lines) + "\n", encoding="utf-8")
    print("[write] reports/10_TRAINING_REPORT.txt")


# ==========================================================================
# MAIN
# ==========================================================================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--regions", nargs="+", default=REGIONS_ALL,
                    choices=REGIONS_ALL)
    ap.add_argument("--epochs-stage1", type=int, default=12)
    ap.add_argument("--epochs-stage2", type=int, default=8)
    ap.add_argument("--lr-stage1", type=float, default=1e-3)
    ap.add_argument("--lr-stage2", type=float, default=1e-5)
    ap.add_argument("--no-finetune", action="store_true")
    ap.add_argument("--no-age", action="store_true",
                    help="disable age branch even where age is available")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--verbose", action="store_true")
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args()

    if args.quick:
        args.epochs_stage1 = 5
        args.epochs_stage2 = 3

    set_seeds(SEED)
    SAVED_MODELS.mkdir(parents=True, exist_ok=True)
    ARTIFACTS.mkdir(parents=True, exist_ok=True)

    print(f"TensorFlow : {tf.__version__}")
    print(f"GPU devices: {tf.config.list_physical_devices('GPU')}")

    results = []
    for region in args.regions:
        try:
            m = train_region(region, args)
            if m:
                results.append(m)
        except Exception as e:
            print(f"[error] {region}: {e}")
            import traceback
            traceback.print_exc()

    write_training_report(results)

    print("\n" + "=" * 70)
    print("DONE")
    print("=" * 70)
    print(f"Models    -> {SAVED_MODELS}")
    print(f"Artifacts -> {ARTIFACTS}")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nInterrupted.", file=sys.stderr)
        sys.exit(130)