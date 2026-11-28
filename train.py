from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

import tensorflow as tf
from tensorflow.keras import callbacks

from config_data import (
    SAVED_MODELS, ARTIFACTS, REPORT_DIR,
    SEED, REGIONS_ALL,
    set_seeds,
    load_split, load_class_weights, load_age_available,
    make_dataset, sanity_check_batch,
)
from model_utils import (
    build_region_model, compile_model, evaluate,
    plot_history, save_history_csv,
    plot_confusion, plot_roc, plot_gradcam_samples,
)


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