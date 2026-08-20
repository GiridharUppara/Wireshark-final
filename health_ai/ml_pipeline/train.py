"""
train.py — Train and evaluate the skin lesion classifier.

Usage:
    python -m health_ai.ml_pipeline.train            # synthetic data, RF
    python -m health_ai.ml_pipeline.train --n 2000   # more synthetic samples
    python -m health_ai.ml_pipeline.train --use-real # real HAM10000 dataset

Outputs (saved to health_ai/artifacts/):
    model.pkl          — trained sklearn pipeline
    metrics.json       — accuracy, precision, recall, F1, ROC-AUC per class
    confusion_matrix.png
    roc_curves.png
    class_report.csv
    training_summary.json
"""

import argparse
import json
import logging
import time
from pathlib import Path

import numpy as np
import pandas as pd

from health_ai.ml_pipeline.dataset import (
    generate_synthetic_dataset,
    load_ham10000,
    preprocess,
    flatten,
    train_val_test_split,
    CLASS_NAMES,
    DATA_DIR,
    ARTIFACTS_DIR,
)
from health_ai.ml_pipeline.model import build_rf_model, save_model, MODEL_PATH

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)


# ------------------------------------------------------------------ #
# Evaluation                                                         #
# ------------------------------------------------------------------ #

def evaluate(model, X_flat_test, y_test, class_names=CLASS_NAMES):
    from sklearn.metrics import (
        accuracy_score, classification_report, confusion_matrix,
        roc_auc_score, precision_recall_fscore_support,
    )

    y_pred = model.predict(X_flat_test)
    y_prob = model.predict_proba(X_flat_test)

    acc = accuracy_score(y_test, y_pred)
    prec, rec, f1, support = precision_recall_fscore_support(y_test, y_pred, average=None, zero_division=0)
    macro_f1 = float(np.mean(f1))

    # ROC-AUC (one-vs-rest)
    try:
        roc_auc = roc_auc_score(y_test, y_prob, multi_class="ovr", average="macro")
    except Exception:
        roc_auc = None

    report = classification_report(y_test, y_pred, target_names=class_names, output_dict=True, zero_division=0)
    cm = confusion_matrix(y_test, y_pred)

    metrics = {
        "accuracy": float(acc),
        "macro_f1": macro_f1,
        "roc_auc_macro_ovr": float(roc_auc) if roc_auc is not None else None,
        "per_class": {
            cls: {
                "precision": float(prec[i]),
                "recall":    float(rec[i]),
                "f1":        float(f1[i]),
                "support":   int(support[i]),
            }
            for i, cls in enumerate(class_names)
        },
    }
    return metrics, report, cm, y_pred, y_prob


def save_plots(cm, y_test, y_prob, class_names=CLASS_NAMES):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from sklearn.metrics import roc_curve, auc
        from sklearn.preprocessing import label_binarize

        # ── Confusion matrix ──────────────────────────────────────
        fig, ax = plt.subplots(figsize=(8, 7))
        im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
        plt.colorbar(im, ax=ax)
        tick_marks = np.arange(len(class_names))
        ax.set_xticks(tick_marks); ax.set_xticklabels(class_names, rotation=45, ha="right")
        ax.set_yticks(tick_marks); ax.set_yticklabels(class_names)
        thresh = cm.max() / 2.0
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                ax.text(j, i, f"{cm[i,j]}", ha="center", va="center",
                        color="white" if cm[i, j] > thresh else "black", fontsize=8)
        ax.set_ylabel("True label"); ax.set_xlabel("Predicted label")
        ax.set_title("Confusion Matrix")
        plt.tight_layout()
        plt.savefig(ARTIFACTS_DIR / "confusion_matrix.png", dpi=100)
        plt.close()
        logger.info("Saved confusion_matrix.png")

        # ── ROC curves ────────────────────────────────────────────
        y_bin = label_binarize(y_test, classes=list(range(len(class_names))))
        fig, ax = plt.subplots(figsize=(8, 6))
        colors = plt.cm.tab10(np.linspace(0, 1, len(class_names)))
        for i, (cls, color) in enumerate(zip(class_names, colors)):
            if y_bin[:, i].sum() == 0:
                continue
            fpr, tpr, _ = roc_curve(y_bin[:, i], y_prob[:, i])
            auc_val = auc(fpr, tpr)
            ax.plot(fpr, tpr, color=color, lw=1.5, label=f"{cls} (AUC={auc_val:.2f})")
        ax.plot([0, 1], [0, 1], "k--", lw=1)
        ax.set_xlabel("False Positive Rate"); ax.set_ylabel("True Positive Rate")
        ax.set_title("ROC Curves (one-vs-rest)")
        ax.legend(loc="lower right", fontsize=8)
        plt.tight_layout()
        plt.savefig(ARTIFACTS_DIR / "roc_curves.png", dpi=100)
        plt.close()
        logger.info("Saved roc_curves.png")

    except Exception as e:
        logger.warning("Could not save plots: %s", e)


# ------------------------------------------------------------------ #
# Main training loop                                                 #
# ------------------------------------------------------------------ #

def train(use_real: bool = False, n_samples: int = 700):
    logger.info("=== Skin Lesion Classifier Training ===")

    # 1. Load data
    if use_real:
        logger.info("Loading HAM10000 dataset from %s", DATA_DIR)
        X, y = load_ham10000(DATA_DIR)
    else:
        logger.info("Generating synthetic dataset (%d samples)", n_samples)
        X, y = generate_synthetic_dataset(n_samples=n_samples)

    logger.info("Dataset: X=%s  y=%s  classes=%s", X.shape, y.shape,
                {CLASS_NAMES[i]: int((y == i).sum()) for i in range(len(CLASS_NAMES))})

    # 2. Preprocess
    X_norm = preprocess(X)
    X_flat = flatten(X_norm)

    # 3. Split
    X_train, X_val, X_test, y_train, y_val, y_test = train_val_test_split(X_flat, y)
    logger.info("Split — train:%d  val:%d  test:%d", len(y_train), len(y_val), len(y_test))

    # 4. Train
    model = build_rf_model()
    t0 = time.perf_counter()
    model.fit(X_train, y_train)
    train_time = time.perf_counter() - t0
    logger.info("Training complete in %.2fs", train_time)

    # 5. Validate
    val_metrics, _, _, _, _ = evaluate(model, X_val, y_val)
    logger.info("Val accuracy=%.4f  macro_f1=%.4f", val_metrics["accuracy"], val_metrics["macro_f1"])

    # 6. Test evaluation
    t_infer = time.perf_counter()
    test_metrics, report, cm, y_pred, y_prob = evaluate(model, X_test, y_test)
    infer_time_ms = (time.perf_counter() - t_infer) / len(y_test) * 1000
    throughput = len(y_test) / (time.perf_counter() - t_infer)

    logger.info("Test accuracy=%.4f  macro_f1=%.4f  roc_auc=%s  latency=%.2fms/sample",
                test_metrics["accuracy"], test_metrics["macro_f1"],
                f"{test_metrics['roc_auc_macro_ovr']:.4f}" if test_metrics["roc_auc_macro_ovr"] else "N/A",
                infer_time_ms)

    # 7. Save artifacts
    save_model(model)

    summary = {
        "dataset": "HAM10000" if use_real else "synthetic",
        "n_total": int(len(y)),
        "n_train": int(len(y_train)),
        "n_val":   int(len(y_val)),
        "n_test":  int(len(y_test)),
        "train_time_s": round(train_time, 3),
        "inference_latency_ms_per_sample": round(infer_time_ms, 4),
        "throughput_samples_per_s": round(throughput, 1),
        "val": {"accuracy": round(val_metrics["accuracy"], 4), "macro_f1": round(val_metrics["macro_f1"], 4)},
        "test": {
            "accuracy": round(test_metrics["accuracy"], 4),
            "macro_f1": round(test_metrics["macro_f1"], 4),
            "roc_auc_macro_ovr": round(test_metrics["roc_auc_macro_ovr"], 4) if test_metrics["roc_auc_macro_ovr"] else None,
        },
    }

    with open(ARTIFACTS_DIR / "metrics.json", "w") as f:
        json.dump({**summary, "per_class": test_metrics["per_class"]}, f, indent=2)

    with open(ARTIFACTS_DIR / "training_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    # Save classification report as CSV
    df_report = pd.DataFrame(report).T
    df_report.to_csv(ARTIFACTS_DIR / "class_report.csv")

    # Save plots
    save_plots(cm, y_test, y_prob)

    logger.info("=== Training complete. Artifacts saved to %s ===", ARTIFACTS_DIR)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--use-real", action="store_true")
    parser.add_argument("--n", type=int, default=700)
    args = parser.parse_args()
    summary = train(use_real=args.use_real, n_samples=args.n)
    print("\n=== TRAINING SUMMARY ===")
    print(json.dumps(summary, indent=2))
