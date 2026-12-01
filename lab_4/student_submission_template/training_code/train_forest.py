from __future__ import annotations

import argparse
from pathlib import Path
import pickle

from aux import log_experiment, month_sine, read_table, trimester_sine
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import balanced_accuracy_score, confusion_matrix


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df = month_sine(df)
    df = trimester_sine(df)

    for c in range(6):
        df[f"cluster_{c}"] = (df["spatial_cluster"] == c).astype(float)

    for s in ["Winter", "Spring", "Summer", "Fall"]:
        df[f"season_{s}"] = (df["Season"] == s).astype(float)

    doy = df["Date"].dt.dayofyear
    df["YDOY_sin"] = np.sin(2 * np.pi * doy / 365.25)
    df["YDOY_cos"] = np.cos(2 * np.pi * doy / 365.25)

    sat_prefixes = (
        "CHL", "DIATO", "DINO", "HAPTO", "GREEN",
        "PROKAR", "PROCHLO", "MICRO", "NANO", "PICO"
    )
    for var in ["CHL", "DIATO", "DINO", "MICRO", "NANO", "PICO"]:
        lag_cols = [
            c for c in df.columns
            if c.startswith(f"{var}_lag") and "uncertainty" not in c
        ]
        if lag_cols:
            df[f"{var}_lag_mean"] = df[lag_cols].mean(axis=1, skipna=True)
            df[f"{var}_lag_max"] = df[lag_cols].max(axis=1, skipna=True)
            df[f"{var}_valid_lags"] = df[lag_cols].notna().sum(axis=1).astype(float)

    noisy_cols = [
        c for c in df.columns
        if ("_uncertainty" in c)
        or (c.startswith(sat_prefixes) and "_lag" in c and not c.endswith(("_lag_mean", "_lag_max")))
    ]
    drop_cols = ["Date", "PN", "Year", "Day", "Season", "spatial_cluster"] + noisy_cols
    return df.drop(columns=[c for c in drop_cols if c in df.columns])


def tune_class_multipliers_grid(y_true: np.ndarray, y_probs: np.ndarray) -> np.ndarray:
    
    best_w = np.array([1.0, 1.0, 1.0, 1.0])
    best_score = balanced_accuracy_score(y_true, np.argmax(y_probs, axis=1))

    # Stage 1: Coarse search across wide multiplicative ranges
    grid_1 = np.geomspace(0.5, 8.0, 15)  # 15 log-spaced steps from 0.5x to 8.0x
    for w1 in grid_1:
        for w2 in grid_1:
            for w3 in grid_1:
                w = np.array([1.0, w1, w2, w3])
                preds = np.argmax(y_probs * w, axis=1)
                score = balanced_accuracy_score(y_true, preds)
                if score > best_score:
                    best_score = score
                    best_w = w

    # Stage 2: Fine search (+/- 35% around the best coarse multipliers)
    for w1 in np.linspace(best_w[1] * 0.65, best_w[1] * 1.35, 11):
        for w2 in np.linspace(best_w[2] * 0.65, best_w[2] * 1.35, 11):
            for w3 in np.linspace(best_w[3] * 0.65, best_w[3] * 1.35, 11):
                w = np.array([1.0, w1, w2, w3])
                preds = np.argmax(y_probs * w, axis=1)
                score = balanced_accuracy_score(y_true, preds)
                if score > best_score:
                    best_score = score
                    best_w = w

    return best_w

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()

    df = read_table(args.data)
    Y_all = df["PN"]
    X_all = engineer_features(df)

    PREPROCESSING_TAG = (
        "Clean RF + lag summaries + drop raw lags/uncertainties + YDOY sin/cos + OOF prob multipliers"
    )

    cv_years = df["Date"].dt.year.values
    validation_years = [2016, 2017, 2018, 2019]
    custom_cv_splits = [
        (np.where(cv_years < yr)[0], np.where(cv_years == yr)[0])
        for yr in validation_years
    ]

    class_weight_vec = ["balanced", "balanced_subsample"]
    tree_depth_vec = [6, 10, 15, None]
    min_sample_split_vec = [2, 5, 10]
    min_samples_leaf_vec = [1, 3, 5]
    max_features_vec = ["sqrt", 0.5]
    random_state = 42

    mean_best = -1.0
    best_cfg = {}

    for weight in class_weight_vec:
        for max_feat in max_features_vec:
            for sample_leaf in min_samples_leaf_vec:
                for sample_split in min_sample_split_vec:
                    for depth in tree_depth_vec:
                        oof_true, oof_pred = [], []
                        for train_index, val_index in custom_cv_splits:
                            clf = RandomForestClassifier(
                                n_estimators=150,
                                class_weight=weight,
                                criterion="gini",
                                max_depth=depth,
                                min_samples_split=sample_split,
                                min_samples_leaf=sample_leaf,
                                max_features=max_feat,
                                n_jobs=-1,
                                random_state=random_state,
                            )
                            clf.fit(X_all.iloc[train_index], Y_all.iloc[train_index])
                            oof_true.append(Y_all.iloc[val_index].values)
                            oof_pred.append(clf.predict(X_all.iloc[val_index]))

                        pooled_score = balanced_accuracy_score(
                            np.concatenate(oof_true), np.concatenate(oof_pred)
                        )
                        if pooled_score > mean_best:
                            mean_best = pooled_score
                            best_cfg = {
                                "class_weight": weight,
                                "criterion": "gini",
                                "max_depth": depth,
                                "min_samples_split": sample_split,
                                "min_samples_leaf": sample_leaf,
                                "max_features": max_feat,
                            }

    print("=" * 45)
    print("     BEST HYPERPARAMETER SEARCH RESULTS     ")
    print("=" * 45)
    print(f"Best Raw Pooled Validation bacc: {mean_best:.4f}")
    for k, v in best_cfg.items():
        print(f"   {k:<20}: {v}")
    print("=" * 45)

    # Collect OOF probabilities with 700 trees
    tree_steps = range(50, 701, 25)
    fold_curves = []
    all_y_true, all_y_probs = [], []

    for train_index, val_index in custom_cv_splits:
        X_tr, X_va = X_all.iloc[train_index], X_all.iloc[val_index]
        Y_tr, Y_va = Y_all.iloc[train_index], Y_all.iloc[val_index]

        big_model = RandomForestClassifier(
            n_estimators=700,
            n_jobs=-1,
            random_state=random_state,
            **best_cfg,
        )
        big_model.fit(X_tr, Y_tr)

        va_probs = big_model.predict_proba(X_va)
        all_y_true.append(Y_va.values)
        all_y_probs.append(va_probs)

        all_tree_probs = np.array(
            [tree.predict_proba(X_va.to_numpy()) for tree in big_model.estimators_]
        )
        fold_scores = [
            balanced_accuracy_score(
                Y_va, np.argmax(np.mean(all_tree_probs[:k], axis=0), axis=1)
            )
            for k in tree_steps
        ]
        fold_curves.append(fold_scores)

    mean_balanced_accuracy_curve = np.mean(fold_curves, axis=0)
    balanced_accuracy_700 = mean_balanced_accuracy_curve[-1]
    window = 4
    threshold = 0.998 * balanced_accuracy_700
    diminished_returns = tree_steps[-1]

    for i in range(len(tree_steps) - window + 1):
        if all(score >= threshold for score in mean_balanced_accuracy_curve[i : i + window]):
            diminished_returns = tree_steps[i]
            break

    y_true_oof = np.concatenate(all_y_true)
    y_probs_oof = np.concatenate(all_y_probs, axis=0)
    labels = [0, 1, 2, 3]

    # Tune class probability multipliers on pooled OOF probabilities
    best_multipliers = tune_class_multipliers_grid(y_true_oof, y_probs_oof)
    y_pred_oof_raw = np.argmax(y_probs_oof, axis=1)
    y_pred_oof_tuned = np.argmax(y_probs_oof * best_multipliers, axis=1)

    raw_oof_bacc = balanced_accuracy_score(y_true_oof, y_pred_oof_raw)
    tuned_oof_bacc = balanced_accuracy_score(y_true_oof, y_pred_oof_tuned)

    print("\n" + "=" * 45)
    print(f" Diminishing Returns Tree Cutoff:  {diminished_returns}")
    print(f" Raw Pooled OOF bacc:              {raw_oof_bacc:.4f}")
    print(f" Tuned Pooled OOF bacc:            {tuned_oof_bacc:.4f}")
    print(f" Learned Class Multipliers:        {np.round(best_multipliers, 3)}")
    print("=" * 45)

    print("\n--- Validation OOF Confusion Matrix (Tuned Recall / Row-Normalized) ---")
    print(pd.DataFrame(
        confusion_matrix(y_true_oof, y_pred_oof_tuned, labels=labels, normalize="true"),
        index=[f"True_{i}" for i in labels],
        columns=[f"Pred_{i}" for i in labels],
    ).round(3), "\n")

    # Holdout 2020 check: compare raw argmax vs OOF-tuned multipliers
    tr_2020 = np.where(cv_years < 2020)[0]
    te_2020 = np.where(cv_years == 2020)[0]
    test_2020_model = RandomForestClassifier(
        n_estimators=diminished_returns,
        n_jobs=-1,
        random_state=random_state,
        **best_cfg,
    )
    test_2020_model.fit(X_all.iloc[tr_2020], Y_all.iloc[tr_2020])
    probs_2020 = test_2020_model.predict_proba(X_all.iloc[te_2020])

    y_2020_raw = np.argmax(probs_2020, axis=1)
    y_2020_tuned = np.argmax(probs_2020 * best_multipliers, axis=1)

    print(f"Test 2020 bacc (Raw argmax):       {balanced_accuracy_score(Y_all.iloc[te_2020], y_2020_raw):.4f}")
    print(f"Test 2020 bacc (Tuned multipliers):{balanced_accuracy_score(Y_all.iloc[te_2020], y_2020_tuned):.4f}")
    print("--- Test 2020 Confusion Matrix (Tuned Recall / Row-Normalized) ---")
    print(pd.DataFrame(
        confusion_matrix(Y_all.iloc[te_2020], y_2020_tuned, labels=labels, normalize="true"),
        index=[f"True_{i}" for i in labels],
        columns=[f"Pred_{i}" for i in labels],
    ).round(3), "\n")

    # Fit final model on all training data and save multipliers + column order
    final_model = RandomForestClassifier(
        n_estimators=diminished_returns,
        n_jobs=-1,
        random_state=random_state,
        **best_cfg,
    )
    final_model.fit(X_all, Y_all)

    model_artifact = {
        "model": final_model,
        "cols": list(X_all.columns),
        "class_multipliers": best_multipliers,
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "wb") as f:
        pickle.dump(model_artifact, f)

    best_hyperparams = {
        "n_estimators": diminished_returns,
        "random_state": random_state,
        "class_multipliers": [round(float(x), 4) for x in best_multipliers],
        **best_cfg,
    }
    log_experiment(
        model_type="RandomForestClassifier",
        preprocessing_tag=PREPROCESSING_TAG,
        val_bacc=tuned_oof_bacc,
        best_params=best_hyperparams,
    )


if __name__ == "__main__":
    main()
#python train_forest.py --data ../../data/classification_task2_train.csv --output ../best_model/model_forest.pkl