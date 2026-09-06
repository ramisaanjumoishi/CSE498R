
import argparse
import json
import os

import pandas as pd
from catboost import CatBoostClassifier, Pool
from sklearn.model_selection import train_test_split

TARGET_COL = "Stage"

NUMERIC_FEATURES = ["Age", "Tumor_Size_mm"]

CATEGORICAL_FEATURES = [
    "Gender",
    "Smoking_Status",
    "Residence",
    "Air_Pollution_Exposure",
    "Biomass_Fuel_Use",
    "Factory_Exposure",
    "Family_History",
    "Diet_Habit",
    "Symptoms",
    "Histology_Type",
]

ALL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES


def parse_args():
    p = argparse.ArgumentParser(description="Train CatBoost lung cancer stage classifier")
    p.add_argument("--data_path", required=True, help="Path to the full dataset CSV")
    p.add_argument("--output_dir", default="artifacts", help="Where to save model + splits")
    p.add_argument("--random_state", type=int, default=42)
    p.add_argument("--iterations", type=int, default=1000)
    p.add_argument("--learning_rate", type=float, default=None, help="If None, CatBoost auto-selects")
    p.add_argument("--depth", type=int, default=6)
    p.add_argument("--early_stopping_rounds", type=int, default=50)
    return p.parse_args()


def load_and_validate(data_path: str) -> pd.DataFrame:
    df = pd.read_csv(data_path)
    missing_cols = set(ALL_FEATURES + [TARGET_COL]) - set(df.columns)
    if missing_cols:
        raise ValueError(f"Dataset is missing expected columns: {missing_cols}")

    # Drop rows with a missing target 
    n_before = len(df)
    df = df.dropna(subset=[TARGET_COL]).reset_index(drop=True)
    if len(df) < n_before:
        print(f"Dropped {n_before - len(df)} rows with missing '{TARGET_COL}'.")

    for col in CATEGORICAL_FEATURES:
        df[col] = df[col].astype(str)

    return df


def _safe_stratify(df: pd.DataFrame, min_count: int = 2):
    """Stratifying requires >= 2 members per class per split. Falls back to
    unstratified splitting (with a warning) if any class is too rare - this
    mainly matters for tiny demo samples, not the full 5000-row dataset."""
    counts = df[TARGET_COL].value_counts()
    rare = counts[counts < min_count]
    if len(rare) > 0:
        print(
            f"Warning: class(es) {list(rare.index)} have < {min_count} samples; "
            "falling back to a non-stratified split. This should not happen on "
            "the full 5000-row dataset."
        )
        return None
    return df[TARGET_COL]


def split_data(df: pd.DataFrame, random_state: int):
    # 70 / 15 / 15 split
    strat1 = _safe_stratify(df)
    train_df, temp_df = train_test_split(
        df,
        test_size=0.30,
        stratify=strat1,
        random_state=random_state,
    )
    strat2 = _safe_stratify(temp_df)
    val_df, test_df = train_test_split(
        temp_df,
        test_size=0.50, 
        stratify=strat2,
        random_state=random_state,
    )
    return (
        train_df.reset_index(drop=True),
        val_df.reset_index(drop=True),
        test_df.reset_index(drop=True),
    )


def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    print(f"Loading data from {args.data_path} ...")
    df = load_and_validate(args.data_path)
    print(f"Total usable rows: {len(df)}")

    train_df, val_df, test_df = split_data(df, args.random_state)
    print(f"Split sizes -> train: {len(train_df)}, val: {len(val_df)}, test: {len(test_df)}")

    #Exact splits so evaluate_model.py
    train_df.to_csv(os.path.join(args.output_dir, "train.csv"), index=False)
    val_df.to_csv(os.path.join(args.output_dir, "val.csv"), index=False)
    test_df.to_csv(os.path.join(args.output_dir, "test.csv"), index=False)

    cat_feature_idx = [ALL_FEATURES.index(c) for c in CATEGORICAL_FEATURES]

    train_pool = Pool(
        data=train_df[ALL_FEATURES],
        label=train_df[TARGET_COL],
        cat_features=cat_feature_idx,
    )
    val_pool = Pool(
        data=val_df[ALL_FEATURES],
        label=val_df[TARGET_COL],
        cat_features=cat_feature_idx,
    )

    model = CatBoostClassifier(
        iterations=args.iterations,
        learning_rate=args.learning_rate,
        depth=args.depth,
        loss_function="MultiClass",
        eval_metric="TotalF1",
        random_seed=args.random_state,
        early_stopping_rounds=args.early_stopping_rounds,
        verbose=100,
    )

    print("Training CatBoost model ...")
    model.fit(train_pool, eval_set=val_pool, use_best_model=True)

    model_path = os.path.join(args.output_dir, "model.cbm")
    model.save_model(model_path)
    print(f"Saved trained model to {model_path}")

    # Save feature
    class_labels = [str(c) for c in model.classes_]
    feature_config = {
        "target_col": TARGET_COL,
        "numeric_features": NUMERIC_FEATURES,
        "categorical_features": CATEGORICAL_FEATURES,
        "all_features": ALL_FEATURES,
        "class_labels": class_labels,
    }
    with open(os.path.join(args.output_dir, "feature_config.json"), "w") as f:
        json.dump(feature_config, f, indent=2)

    training_log = {
        "best_iteration": model.get_best_iteration(),
        "best_score": model.get_best_score(),
        "params": model.get_params(),
        "train_rows": len(train_df),
        "val_rows": len(val_df),
        "test_rows": len(test_df),
    }
    with open(os.path.join(args.output_dir, "training_log.json"), "w") as f:
        json.dump(training_log, f, indent=2, default=str)

    print("Done. Run evaluate_model.py next to score the held-out test set.")


if __name__ == "__main__":
    main()
