from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import tensorflow as tf
from tensorflow.keras import layers, Model, optimizers
from tensorflow.keras.applications import EfficientNetB0

from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, roc_auc_score, roc_curve,
)

from config_data import IMG_SIZE, CLASS_NAMES, SEED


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

    fig, axes = plt.subplots(n, 3, figsize=(12, 4 * n))
    if n == 1:
        axes = np.expand_dims(axes, 0)

    for i, (_, row) in enumerate(samples.iterrows()):
        try:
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

            axes[i, 0].imshow(img)
            axes[i, 0].set_title(f"{title}\nOriginal", fontsize=9)
            axes[i, 0].axis("off")

            im = axes[i, 1].imshow(hm, cmap="jet", vmin=0, vmax=1)
            axes[i, 1].set_title("Grad-CAM heatmap", fontsize=9)
            axes[i, 1].axis("off")
            plt.colorbar(im, ax=axes[i, 1], fraction=0.046, pad=0.04)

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