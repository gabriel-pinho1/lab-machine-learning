from __future__ import annotations

import argparse
from pathlib import Path
import pickle

from aux import log_experiment, month_sine, read_table, trimester_sine
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, f1_score


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    # Copy of original data
    df = df.copy()

    # Cyclical variables
    df = month_sine(df)
    df = trimester_sine(df)

    doy = df["Date"].dt.dayofyear
    df["YDOY_sin"] = np.sin(2 * np.pi * doy / 365.25)
    df["YDOY_cos"] = np.cos(2 * np.pi * doy / 365.25)

    # One-hot encoding for spatial cluster and season -- allowing for isolation of the clusters and seasons
    # without weighting one season/cluster more than another
    for c in range(6):
        df[f"cluster_{c}"] = (df["spatial_cluster"] == c).astype(float)

    for s in ["Winter", "Spring", "Summer", "Fall"]:
        df[f"season_{s}"] = (df["Season"] == s).astype(float)

    # Detects NaN in the satellite data (Since DIATO and PICO fail on the same days and CHL fails on another
    # set of data, two flag variables are enough to capture this missing data)
    df["CHL_valid"] = df["CHL_lag0"].notna().astype(float)
    df["PHYTO_valid"] = df["DIATO_lag0"].notna().astype(float)

    # Relevant biological variables without the duplicated NANO and PICO columns
    bio_vars = ["CHL", "DIATO", "DINO", "HAPTO", "GREEN", "PROKAR", "PROCHLO", "MICRO"]

    # Moving average for 7, 15 and 30 days for the biological variables, to capture patterns
    # without always getting NaN due to the lack of daily satellite measurements
    new_features = {}
    for var in bio_vars:
        cols_7 = [f"{var}_lag{i}" for i in range(8) if f"{var}_lag{i}" in df.columns]
        cols_15 = [f"{var}_lag{i}" for i in range(16) if f"{var}_lag{i}" in df.columns]
        cols_30 = [f"{var}_lag{i}" for i in range(31) if f"{var}_lag{i}" in df.columns]

        new_features[f"{var}_mean7"] = df[cols_7].mean(axis=1)
        new_features[f"{var}_mean15"] = df[cols_15].mean(axis=1)
        new_features[f"{var}_mean30"] = df[cols_30].mean(axis=1)

    # Accounts for the amount of days in 30 days that had valid data and not NaN
    # This gives the possibility to quantify the confidence in the moving average calculated before
    # (a moving average over a month with 20 data points is more trustworthy than one that only used 2 data points)
    chl_cols_30 = [f"CHL_lag{i}" for i in range(31) if f"CHL_lag{i}" in df.columns]
    phyto_cols_30 = [f"DIATO_lag{i}" for i in range(31) if f"DIATO_lag{i}" in df.columns]
    new_features["CHL_valid_count30"] = df[chl_cols_30].notna().sum(axis=1).astype(float)
    new_features["PHYTO_valid_count30"] = df[phyto_cols_30].notna().sum(axis=1).astype(float)

    # Physical and biological interaction features to capture bloom triggers:
    # - CHL_x_DIATO combines total chlorophyll with diatom fraction over the last week
    # - SST_diff_7 captures recent water cooling caused by coastal upwelling
    # - UI_sum_15 measures cumulative nutrient-bringing upwelling over the last 15 days
    new_features["CHL_x_DIATO"] = new_features["CHL_mean7"] * new_features["DIATO_mean7"]
    if "SST_lag0" in df.columns and "SST_lag7" in df.columns:
        new_features["SST_diff_7"] = df["SST_lag0"] - df["SST_lag7"]
    ui_cols_15 = [f"UI_lag{i}" for i in range(16) if f"UI_lag{i}" in df.columns]
    if ui_cols_15:
        new_features["UI_sum_15"] = df[ui_cols_15].sum(axis=1)

    df = pd.concat([df, pd.DataFrame(new_features, index=df.index)], axis=1)

    # This block cleans redundant and sparse columns:
    # - All uncertainty columns
    # - NANO and PICO due to exact correlation with HAPTO and GREEN (r = 1.0)
    # - For SST and UI (which have complete data), all 45 lags are maintained
    # - For biological variables with sparse data, only lag0 is kept alongside the rolling averages
    cols_to_drop = []
    for c in df.columns:
        if "_uncertainty" in c:
            cols_to_drop.append(c)
        elif c.startswith(("NANO_", "PICO_")):
            cols_to_drop.append(c)
        elif "_lag" in c:
            lag_num = int(c.split("_lag")[1])
            if not c.startswith(("SST_", "UI_")) and lag_num > 0:
                cols_to_drop.append(c)

    meta_cols = ["Date", "PN", "Year", "Month", "Day", "YDOY", "Season", "spatial_cluster"]
    all_drop = set(cols_to_drop + meta_cols)

    return df.drop(columns=[c for c in all_drop if c in df.columns])


# A balanced metric is used to choose the tree hyperparameters
# BAcc only accounts for the real cases that were caught
# However, this can lead the model to emit a lot of false positives just to ensure
# that it does not fail on the days with certain classes.
# For this, the F1 score, which weights not only recall but also precision, is also included
# Weights of 0.85 and 0.15 are given to BAcc and F1, respectively, to maximize BAcc while penalizing
# excessive false alarms
def selection_metric(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    bacc = balanced_accuracy_score(y_true, y_pred)
    macro_f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)
    return 0.85 * bacc + 0.15 * macro_f1


# The model returns a vector of probabilities for each class, with these values summing to one.
# However, in the case that the return is, for example, [0.62, 0.14, 0.16, 0.08], if the weights given to each prediction
# are equal, the model will always detect class 0, even if 0.14 is a very high value for a rare class such as Class 1.
# Thus, to compensate for this, we fix the weight given to Class 0 (most common) and iterate over the other 3 weights.
# Here we optimize purely for Balanced Accuracy and set a lower bound of 0.8 so no middle class gets completely erased
def tune_class_multipliers_grid(y_true: np.ndarray, y_probs: np.ndarray) -> np.ndarray:
    best_w = np.array([1.0, 1.0, 1.0, 1.0])
    best_score = balanced_accuracy_score(y_true, np.argmax(y_probs, axis=1))

    # First coarse search using a geometric grid bounded between 0.8 and 8.0
    grid_1 = np.geomspace(0.8, 8.0, 14)
    for w1 in grid_1:
        for w2 in grid_1:
            for w3 in grid_1:
                w = np.array([1.0, w1, w2, w3])
                preds = np.argmax(y_probs * w, axis=1)
                score = balanced_accuracy_score(y_true, preds)
                if score > best_score:
                    best_score = score
                    best_w = w

    # Fine tuning around the best weights found above
    for w1 in np.linspace(best_w[1] * 0.75, best_w[1] * 1.25, 9):
        for w2 in np.linspace(best_w[2] * 0.75, best_w[2] * 1.25, 9):
            for w3 in np.linspace(best_w[3] * 0.75, best_w[3] * 1.25, 9):
                w = np.array([1.0, w1, w2, w3])
                preds = np.argmax(y_probs * w, axis=1)
                score = balanced_accuracy_score(y_true, preds)
                if score > best_score:
                    best_score = score
                    best_w = w

    return best_w


# Option 1: Temporal validation with average by spatial cluster
def run_cluster_weighted_cv(
    X_all: pd.DataFrame,
    Y_all: pd.Series,
    clusters_all: np.ndarray,
    cv_splits: list,
    random_state: int = 42,
):
    # Hyperparameters grid for Random Forest
    param_grid = [
        {
            "class_weight": weight,
            "criterion": "gini",
            "max_depth": depth,
            "min_samples_split": split,
            "min_samples_leaf": leaf,
            "max_features": feat,
        }
        for weight in ["balanced", "balanced_subsample"]
        for feat in ["sqrt", 0.3]
        for leaf in [2, 5, 10]
        for split in [2, 8]
        for depth in [6, 10, 14]
    ]

    best_score = -1.0
    best_cfg = {}

    # Evaluates each combination of hyperparameters per year
    for cfg in param_grid:
        oof_true, oof_pred, oof_clusters = [], [], []
        for train_idx, val_idx in cv_splits:
            clf = RandomForestClassifier(
                n_estimators=150,
                n_jobs=-1,
                random_state=random_state,
                **cfg,
            )
            clf.fit(X_all.iloc[train_idx], Y_all.iloc[train_idx])
            # The real values, predicted values and cluster identifier are stored for each validation split
            # to be used at the end
            oof_true.append(Y_all.iloc[val_idx].values)
            oof_pred.append(clf.predict(X_all.iloc[val_idx]))
            oof_clusters.append(clusters_all[val_idx])

        y_t = np.concatenate(oof_true)
        y_p = np.concatenate(oof_pred)
        c_all = np.concatenate(oof_clusters)

        # Calculates the score separately by main clusters and averages
        # Clusters 1 and 3 are left out due to the low amount of samples, which may lead to an unstable metric
        cluster_scores = []
        for c_id in [0, 2, 4, 5]:
            mask = c_all == c_id
            if np.sum(mask) > 0:
                cluster_scores.append(selection_metric(y_t[mask], y_p[mask]))

        mean_cluster_score = float(np.mean(cluster_scores))
        if mean_cluster_score > best_score:
            best_score = mean_cluster_score
            best_cfg = cfg

    # Uses 500 trees to reduce noise for final validation and multiplier optimization
    all_y_true, all_y_probs = [], []
    for train_idx, val_idx in cv_splits:
        model = RandomForestClassifier(
            n_estimators=500,
            n_jobs=-1,
            random_state=random_state,
            **best_cfg,
        )
        model.fit(X_all.iloc[train_idx], Y_all.iloc[train_idx])
        all_y_true.append(Y_all.iloc[val_idx].values)
        all_y_probs.append(model.predict_proba(X_all.iloc[val_idx]))

    y_true_oof = np.concatenate(all_y_true)
    y_probs_oof = np.concatenate(all_y_probs, axis=0)
    best_multipliers = tune_class_multipliers_grid(y_true_oof, y_probs_oof)

    # Trains the final model on the full training dataset
    final_model = RandomForestClassifier(
        n_estimators=500,
        n_jobs=-1,
        random_state=random_state,
        **best_cfg,
    )
    final_model.fit(X_all, Y_all)

    artifact = {
        "mode": "single_model",
        "model": final_model,
        "cols": list(X_all.columns),
        "class_multipliers": best_multipliers,
    }
    return artifact, best_cfg, y_true_oof, y_probs_oof, best_multipliers


# Option 2: Four models specialized by cluster
def run_four_cluster_models(
    X_all: pd.DataFrame,
    Y_all: pd.Series,
    clusters_all: np.ndarray,
    cv_splits: list,
    random_state: int = 42,
):
    # Defines these 4 groups to assure that each has enough data
    # Clusters 1 and 3 only have a combined 13 data points, that is why they are brought together
    # with cluster 2 in order to be covered
    cluster_groups = {
        "group_0": [0],
        "group_4": [4],
        "group_5": [5],
        "group_1_2_3": [1, 2, 3],
    }

    param_grid = [
        {
            "class_weight": weight,
            "max_depth": depth,
            "min_samples_leaf": leaf,
            "max_features": "sqrt",
        }
        for weight in ["balanced", "balanced_subsample"]
        for leaf in [2, 5, 10]
        for depth in [5, 8, 12]
    ]

    best_cfgs_by_group = {}
    oof_true_all, oof_probs_all = [], []

    # Hyperparameter tuning per spatial group
    # For example, the model for cluster 4 only trains with data of cluster 4 and also validates on data of
    # cluster 4. Each model has the freedom of choosing the hyperparameters of its tree
    for group_name, c_list in cluster_groups.items():
        group_mask = np.isin(clusters_all, c_list)
        best_score = -1.0
        best_cfg = param_grid[0]

        for cfg in param_grid:
            g_true, g_pred = [], []
            for train_idx, val_idx in cv_splits:
                tr_mask = np.intersect1d(train_idx, np.where(group_mask)[0])
                va_mask = np.intersect1d(val_idx, np.where(group_mask)[0])

                if len(va_mask) == 0 or len(tr_mask) == 0:
                    continue

                clf = RandomForestClassifier(
                    n_estimators=150,
                    n_jobs=-1,
                    random_state=random_state,
                    **cfg,
                )
                clf.fit(X_all.iloc[tr_mask], Y_all.iloc[tr_mask])
                g_true.append(Y_all.iloc[va_mask].values)
                g_pred.append(clf.predict(X_all.iloc[va_mask]))

            if len(g_true) > 0:
                score = selection_metric(np.concatenate(g_true), np.concatenate(g_pred))
                if score > best_score:
                    best_score = score
                    best_cfg = cfg

        best_cfgs_by_group[group_name] = best_cfg

    # Combined probabilities of the 4 specialist models brought together
    for train_idx, val_idx in cv_splits:
        fold_probs = np.zeros((len(val_idx), 4))
        for group_name, c_list in cluster_groups.items():
            group_mask = np.isin(clusters_all, c_list)
            tr_sub = np.intersect1d(train_idx, np.where(group_mask)[0])
            va_rel = np.where(np.isin(clusters_all[val_idx], c_list))[0]
            va_abs = val_idx[va_rel]

            if len(va_abs) == 0:
                continue

            model = RandomForestClassifier(
                n_estimators=400,
                n_jobs=-1,
                random_state=random_state,
                **best_cfgs_by_group[group_name],
            )
            model.fit(X_all.iloc[tr_sub], Y_all.iloc[tr_sub])

            # Aligns the predicted probability columns in case a rare class was absent in that cluster's training split
            probs = model.predict_proba(X_all.iloc[va_abs])
            for idx_cls, cls_label in enumerate(model.classes_):
                fold_probs[va_rel, int(cls_label)] = probs[:, idx_cls]

        oof_true_all.append(Y_all.iloc[val_idx].values)
        oof_probs_all.append(fold_probs)

    y_true_oof = np.concatenate(oof_true_all)
    y_probs_oof = np.concatenate(oof_probs_all, axis=0)
    best_multipliers = tune_class_multipliers_grid(y_true_oof, y_probs_oof)

    # Final training for each spatial group using all available years
    final_models = {}
    for group_name, c_list in cluster_groups.items():
        group_mask = np.isin(clusters_all, c_list)
        m = RandomForestClassifier(
            n_estimators=400,
            n_jobs=-1,
            random_state=random_state,
            **best_cfgs_by_group[group_name],
        )
        m.fit(X_all.iloc[group_mask], Y_all.iloc[group_mask])
        final_models[group_name] = {
            "clusters": c_list,
            "estimator": m,
        }

    artifact = {
        "mode": "four_cluster_models",
        "models": final_models,
        "cols": list(X_all.columns),
        "class_multipliers": best_multipliers,
    }
    return artifact, best_cfgs_by_group, y_true_oof, y_probs_oof, best_multipliers


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()

    df = read_table(args.data)
    Y_all = df["PN"]
    clusters_all = df["spatial_cluster"].values
    X_all = engineer_features(df)

    # Validation year splits
    cv_years = df["Date"].dt.year.values
    validation_years = [2016, 2018, 2019]
    custom_cv_splits = [
        (np.where(cv_years < yr)[0], np.where(cv_years == yr)[0])
        for yr in validation_years
    ]

    # Option 1
    #artifact, best_cfg, y_true_oof, y_probs_oof, best_multipliers = run_cluster_weighted_cv(
    #     X_all, Y_all, clusters_all, custom_cv_splits
    #)
    #PREPROCESSING_TAG = "Clean bio lag0 + rolling7_15_30 + physical interactions + cluster weighted CV"

    # Option 2
    artifact, best_cfg, y_true_oof, y_probs_oof, best_multipliers = run_four_cluster_models(
        X_all, Y_all, clusters_all, custom_cv_splits
    )
    PREPROCESSING_TAG = "Clean bio lag0 + rolling7_15_30 + physical interactions + 4 cluster specialist models"

    y_pred_raw = np.argmax(y_probs_oof, axis=1)
    y_pred_tuned = np.argmax(y_probs_oof * best_multipliers, axis=1)

    raw_bacc = balanced_accuracy_score(y_true_oof, y_pred_raw)
    tuned_bacc = balanced_accuracy_score(y_true_oof, y_pred_tuned)

    print("=" * 50)
    print(f"BAcc Validacao sem multiplicadores : {raw_bacc:.4f}")
    print(f"BAcc Validacao com multiplicadores : {tuned_bacc:.4f}")
    print(f"Multiplicadores aprendidos         : {np.round(best_multipliers, 3)}")
    print("=" * 50)

    print("\nMatriz de Confusao Validacao (Recall por classe):")
    labels = [0, 1, 2, 3]
    print(pd.DataFrame(
        confusion_matrix(y_true_oof, y_pred_tuned, labels=labels, normalize="true"),
        index=[f"Real_{i}" for i in labels],
        columns=[f"Prev_{i}" for i in labels],
    ).round(3), "\n")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "wb") as f:
        pickle.dump(artifact, f)

    log_experiment(
        model_type="RandomForestClassifier",
        preprocessing_tag=PREPROCESSING_TAG,
        val_bacc=tuned_bacc,
        best_params={"multipliers": [round(float(x), 4) for x in best_multipliers], **best_cfg},
    )


if __name__ == "__main__":
    main()
# python train_forest_Dinis.py --data ../../data/classification_task2_train.csv --output ../best_model/model_forest_Dinis.pkl