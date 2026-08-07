
import argparse
import json
import os

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)


def parse_args():
    p = argparse.ArgumentParser(description="CatBoost lung cancer stage model")
    p.add_argument(
        "--artifacts_dir", default="artifacts", help="Dir produced by train_model.py"
    )
    p.add_argument(
        "--split",
        default="test",
        choices=["train", "val", "test"],
        help="Which saved split to evaluate on",
    )
    return p.parse_args()


def main():
    args = parse_args()

    with open(os.path.join(args.artifacts_dir, "feature_config.json")) as f:
        config = json.load(f)

    target_col = config["target_col"]
    all_features = config["all_features"]
    categorical_features = config["categorical_features"]

    model = CatBoostClassifier()
    model.load_model(os.path.join(args.artifacts_dir, "model.cbm"))

    data_path = os.path.join(args.artifacts_dir, f"{args.split}.csv")
    df = pd.read_csv(data_path)
    for col in categorical_features:
        df[col] = df[col].astype(str)

    X = df[all_features]
    y_true = df[target_col].astype(str).values

    y_pred = model.predict(X).flatten().astype(str)

    class_labels = [str(c) for c in model.classes_]

    accuracy = accuracy_score(y_true, y_pred)

    precision_macro, recall_macro, f1_macro, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=class_labels, average="macro", zero_division=0
    )
    precision_weighted, recall_weighted, f1_weighted, _ = (
        precision_recall_fscore_support(
            y_true, y_pred, labels=class_labels, average="weighted", zero_division=0
        )
    )

    per_class_report = classification_report(
        y_true, y_pred, labels=class_labels, output_dict=True, zero_division=0
    )

    cm = confusion_matrix(y_true, y_pred, labels=class_labels)
    confusion_matrix_dict = {
        "labels": class_labels,
        "matrix": cm.tolist(), 
    }

    results = {
        "split": args.split,
        "n_samples": len(df),
        "class_labels": class_labels,
        "accuracy": accuracy,
        "macro_avg": {
            "precision": precision_macro,
            "recall": recall_macro,
            "f1_score": f1_macro,
        },
        "weighted_avg": {
            "precision": precision_weighted,
            "recall": recall_weighted,
            "f1_score": f1_weighted,
        },
        "per_class": {
            label: {
                "precision": per_class_report[label]["precision"],
                "recall": per_class_report[label]["recall"],
                "f1_score": per_class_report[label]["f1-score"],
                "support": per_class_report[label]["support"],
            }
            for label in class_labels
        },
        "confusion_matrix": confusion_matrix_dict,
    }

    out_path = os.path.join(args.artifacts_dir, f"{args.split}_evaluation.json")
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)

    print(f"Evaluation ({args.split} split, n={len(df)}):")
    print(f"  Accuracy       : {accuracy:.4f}")
    print(f"  Macro Precision: {precision_macro:.4f}")
    print(f"  Macro Recall   : {recall_macro:.4f}")
    print(f"  Macro F1       : {f1_macro:.4f}")
    print(f"Full report saved to {out_path}")


if __name__ == "__main__":
    main()
