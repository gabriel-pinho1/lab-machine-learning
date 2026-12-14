from __future__ import annotations

import argparse
import copy
from pathlib import Path
import pickle

from aux import flag_chl, log_experiment, missing_value_count, read_table, rolling_averages
from joblib import Parallel, delayed
import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, log_loss
from sklearn.model_selection import ParameterGrid
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler


def prepare_split(
    X: pd.DataFrame,
    Y: pd.Series,
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    num_cols: list[str],
    binary_cols: list[str],
):
    X_tr, Y_tr = X.iloc[train_idx].copy(), Y.iloc[train_idx].copy()
    X_val, Y_val = X.iloc[val_idx].copy(), Y.iloc[val_idx].copy()

    num_scaler = StandardScaler()
    X_tr_num = num_scaler.fit_transform(X_tr[num_cols])
    X_val_num = num_scaler.transform(X_val[num_cols])

    sat_prefixes = (
        "CHL", "DIATO", "DINO", "HAPTO", "GREEN",
        "PROKAR", "PROCHLO", "MICRO", "NANO", "PICO",
    )
    chl_cols = [c for c in X_tr.columns if c.startswith(sat_prefixes)]
    if chl_cols:
        chl_scaler = StandardScaler()
        X_tr_chl = np.nan_to_num(chl_scaler.fit_transform(X_tr[chl_cols]), nan=0.0)
        X_val_chl = np.nan_to_num(chl_scaler.transform(X_val[chl_cols]), nan=0.0)

        X_tr_mat = np.hstack([X_tr_chl, X_tr_num, X_tr[binary_cols].values])
        X_val_mat = np.hstack([X_val_chl, X_val_num, X_val[binary_cols].values])
    else:
        X_tr_mat = np.hstack([X_tr_num, X_tr[binary_cols].values])
        X_val_mat = np.hstack([X_val_num, X_val[binary_cols].values])

    return X_tr_mat, Y_tr.values, X_val_mat, Y_val.values


def fit_mlp_with_val_early_stopping(
    params: dict,
    X_tr: np.ndarray,
    Y_tr: np.ndarray,
    X_va: np.ndarray,
    Y_va: np.ndarray,
    max_epochs: int = 2000,
    patience: int = 25,
    tol: float = 1e-4,
    random_state: int = 42,
) -> tuple[MLPClassifier, int]:
    clean_params = {k: v for k, v in params.items() if k != "early_stopping"}
    model = MLPClassifier(**clean_params, early_stopping=False, random_state=random_state)

    classes = np.array([0, 1, 2, 3])
    best_loss = np.inf
    best_epoch = 1
    best_coefs = None
    best_intercepts = None
    epochs_without_improvement = 0

    for epoch in range(1, max_epochs + 1):
        if epoch == 1:
            model.partial_fit(X_tr, Y_tr, classes=classes)
        else:
            model.partial_fit(X_tr, Y_tr)

        val_probs = model.predict_proba(X_va)
        val_loss = log_loss(Y_va, val_probs, labels=classes)

        if val_loss < best_loss - tol:
            best_loss = val_loss
            best_epoch = epoch
            best_coefs = copy.deepcopy(model.coefs_)
            best_intercepts = copy.deepcopy(model.intercepts_)
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= patience:
                break

    if best_coefs is not None:
        model.coefs_ = best_coefs
        model.intercepts_ = best_intercepts

    return model, best_epoch


def fit_mlp_fixed_epochs(
    params: dict,
    X_tr: np.ndarray,
    Y_tr: np.ndarray,
    n_epochs: int,
    random_state: int = 42,
) -> MLPClassifier:
    clean_params = {k: v for k, v in params.items() if k != "early_stopping"}
    model = MLPClassifier(**clean_params, early_stopping=False, random_state=random_state)
    classes = np.array([0, 1, 2, 3])

    for epoch in range(1, max(1, n_epochs) + 1):
        if epoch == 1:
            model.partial_fit(X_tr, Y_tr, classes=classes)
        else:
            model.partial_fit(X_tr, Y_tr)

    return model


def _search_best_weights(
    y_true: np.ndarray, y_probs: np.ndarray, weight_grid: np.ndarray, batch_size: int = 512
) -> np.ndarray:
    counts = np.bincount(y_true, minlength=4)
    n_present = max(1, int((counts > 0).sum()))
    class_weights = np.where(counts > 0, 1.0 / (n_present * np.maximum(counts, 1)), 0.0)
    sample_weights = class_weights[y_true]

    best_score = -1.0
    best_w = weight_grid[0]

    for start in range(0, len(weight_grid), batch_size):
        W = weight_grid[start : start + batch_size]
        preds = np.argmax(y_probs[:, None, :] * W[None, :, :], axis=2)
        scores = sample_weights @ (preds == y_true[:, None])

        idx = int(np.argmax(scores))
        if scores[idx] > best_score:
            best_score = float(scores[idx])
            best_w = W[idx]

    return best_w


def tune_class_multipliers_grid(y_true: np.ndarray, y_probs: np.ndarray) -> np.ndarray:
    grid_1 = np.geomspace(0.7, 4.0, 13)
    g1, g2, g3 = np.meshgrid(grid_1, grid_1, grid_1, indexing="ij")
    coarse_W = np.column_stack([np.ones(g1.size), g1.ravel(), g2.ravel(), g3.ravel()])
    best_w = _search_best_weights(y_true, y_probs, coarse_W)

    f1, f2, f3 = np.meshgrid(
        np.linspace(max(0.7, best_w[1] * 0.8), min(4.0, best_w[1] * 1.2), 9),
        np.linspace(max(0.7, best_w[2] * 0.8), min(4.0, best_w[2] * 1.2), 9),
        np.linspace(max(0.7, best_w[3] * 0.8), min(4.0, best_w[3] * 1.2), 9),
        indexing="ij",
    )
    fine_W = np.column_stack([np.ones(f1.size), f1.ravel(), f2.ravel(), f3.ravel()])
    return _search_best_weights(y_true, y_probs, fine_W)


def _evaluate_params(params: dict, folds: list):
    oof_true, oof_probs, best_epochs = [], [], []

    for _, X_tr, Y_tr, X_va, Y_va in folds:
        model, best_ep = fit_mlp_with_val_early_stopping(
            params, X_tr, Y_tr, X_va, Y_va
        )
        oof_true.append(Y_va)
        oof_probs.append(model.predict_proba(X_va))
        best_epochs.append(best_ep)

    y_true_oof = np.concatenate(oof_true)
    y_probs_oof = np.concatenate(oof_probs, axis=0)

    multipliers = tune_class_multipliers_grid(y_true_oof, y_probs_oof)
    tuned_oof_bacc = balanced_accuracy_score(
        y_true_oof, np.argmax(y_probs_oof * multipliers, axis=1)
    )
    avg_best_epochs = int(np.round(np.mean(best_epochs)))

    return params, tuned_oof_bacc, multipliers, avg_best_epochs


def tune_hyperparameters_nn(folds: list, param_grid: list, n_jobs: int = -1):
    results = Parallel(n_jobs=n_jobs)(
        delayed(_evaluate_params)(params, folds) for params in param_grid
    )
    return max(results, key=lambda r: r[1])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()

    df = read_table(args.data)
    df = rolling_averages(df)

    sat_prefixes = (
        "CHL", "DIATO", "DINO", "HAPTO", "GREEN",
        "PROKAR", "PROCHLO", "MICRO", "NANO", "PICO",
    )

    for c in range(6):
        df[f"cluster_{c}"] = (df["spatial_cluster"] == c).astype(float)

    for s in ["Winter", "Spring", "Summer", "Fall"]:
        df[f"season_{s}"] = (df["Season"] == s).astype(float)

    doy = df["Date"].dt.dayofyear
    df["YDOY_sin"] = np.sin(2 * np.pi * doy / 365.25)
    df = flag_chl(df)

    keep_lags = tuple(f"_lag{i}" for i in range(50))

    noisy_cols = [
        c for c in df.columns
        if ("_uncertainty" in c)
        or (c.startswith(sat_prefixes) and "_lag" in c and not c.endswith(keep_lags))
    ]

    clusters_all = df["spatial_cluster"].values
    years = df["Date"].dt.year.values
    Y_all = df["PN"]
    X_all = df.drop(
        columns=["Date", "PN", "Year", "Month", "Day", "Season", "spatial_cluster"] + noisy_cols
    )
    X_all = missing_value_count(X_all)

    PREPROCESSING_TAG = (
        "flag CHL + drop Year + drop Month + drop Day + "
        "replace Season + replace cluster + drop uncertainty + rolling average 30 + "
        "rolling average 7 + val-fold early stopping + missing value count + nested CV"
    )

    binary_cols = [
        c for c in X_all.columns if c.startswith(("cluster_", "season_", "CHL_flag"))
    ]
    chl_cols = [
        c for c in X_all.columns if c.startswith(sat_prefixes) and c not in binary_cols
    ]
    num_cols = [c for c in X_all.columns if c not in binary_cols + chl_cols]

    param_grid = list(
        ParameterGrid({
            "hidden_layer_sizes": [(4,), (8,), (16,), (32,), (32, 16), (8, 4)],
            "activation": ["relu", "tanh"],
            "solver": ["adam"],
            "alpha": [0.001, 0.01, 0.1, 1.0, 10, 100],
        })
    )

    # Pick validation and test years manually
    val_years = [2013, 2016, 2017, 2018, 2019,]
    test_years = [2016, 2017, 2018, 2019,]

    outer_results = []
    all_test_true = []
    all_test_pred_tuned = []
    all_test_clusters = []

    for test_yr in test_years:
        inner_val_years = [yr for yr in val_years if yr != test_yr]
        if not inner_val_years:
            raise ValueError(f"No validation years remaining when holding out test year {test_yr}.")

        inner_folds = [
            (
                yr,
                *prepare_split(
                    X_all,
                    Y_all,
                    np.where((years != test_yr) & (years != yr))[0],
                    np.where(years == yr)[0],
                    num_cols,
                    binary_cols,
                ),
            )
            for yr in inner_val_years
        ]

        best_params, inner_val_bacc, best_multipliers, best_epochs = tune_hyperparameters_nn(
            inner_folds, param_grid
        )

        # Outer test evaluation on test_yr using the epoch count learned on inner_folds
        test_mask = years == test_yr
        X_tr_test, Y_tr_test, X_te, Y_te = prepare_split(
            X_all,
            Y_all,
            np.where(~test_mask)[0],
            np.where(test_mask)[0],
            num_cols,
            binary_cols,
        )

        outer_model = fit_mlp_fixed_epochs(
            best_params, X_tr_test, Y_tr_test, n_epochs=best_epochs
        )

        probs_test = outer_model.predict_proba(X_te)
        y_te_pred_raw = np.argmax(probs_test, axis=1)
        y_te_pred_tuned = np.argmax(probs_test * best_multipliers, axis=1)

        raw_test_bacc = balanced_accuracy_score(Y_te, y_te_pred_raw)
        tuned_test_bacc = balanced_accuracy_score(Y_te, y_te_pred_tuned)

        all_test_true.append(Y_te)
        all_test_pred_tuned.append(y_te_pred_tuned)
        all_test_clusters.append(clusters_all[test_mask])

        outer_results.append({
            "test_year": test_yr,
            "n_samples": len(Y_te),
            "inner_val_bacc": inner_val_bacc,
            "raw_test_bacc": raw_test_bacc,
            "tuned_test_bacc": tuned_test_bacc,
            "best_params": best_params,
            "best_epochs": best_epochs,
            "multipliers": best_multipliers,
        })

        print(
            f"Test Year {test_yr} (n={len(Y_te)}, epochs={best_epochs}) | "
            f"Raw Test BAcc: {raw_test_bacc:.4f} | "
            f"Tuned Test BAcc: {tuned_test_bacc:.4f} | "
            f"Params: {best_params}"
        )

    total_test_samples = sum(r["n_samples"] for r in outer_results)
    nested_raw_test_bacc = sum(
        (r["n_samples"] / total_test_samples) * r["raw_test_bacc"] for r in outer_results
    )
    nested_tuned_test_bacc = sum(
        (r["n_samples"] / total_test_samples) * r["tuned_test_bacc"] for r in outer_results
    )

    best_fold = max(outer_results, key=lambda r: r["inner_val_bacc"])
    final_params = best_fold["best_params"]
    final_epochs = best_fold["best_epochs"]
    final_multipliers = best_fold["multipliers"]

    y_true_test_all = np.concatenate(all_test_true)
    y_pred_test_all = np.concatenate(all_test_pred_tuned)
    clusters_test_all = np.concatenate(all_test_clusters)
    labels = [0, 1, 2, 3]

    print("\n=== Nested Test Summary ===")
    print(f"Weighted Raw Test BAcc  : {nested_raw_test_bacc:.4f}")
    print(f"Weighted Tuned Test BAcc: {nested_tuned_test_bacc:.4f}")
    print(f"Final Hyperparameters   : {final_params} (epochs={final_epochs})")
    print(f"Final Multipliers       : {np.round(final_multipliers, 3)}")

    print("\n--- Overall Test Confusion Matrix (Tuned Recall / Row-Normalized) ---")
    print(
        pd.DataFrame(
            confusion_matrix(
                y_true_test_all, y_pred_test_all, labels=labels, normalize="true"
            ),
            index=[f"True_{i}" for i in labels],
            columns=[f"Pred_{i}" for i in labels],
        ).round(3),
        "\n",
    )

    for cluster_id in sorted(np.unique(clusters_test_all)):
        c_mask = clusters_test_all == cluster_id
        y_true_c = y_true_test_all[c_mask]
        y_pred_c = y_pred_test_all[c_mask]
        c_bacc = balanced_accuracy_score(y_true_c, y_pred_c)

        print(
            f"--- Test Confusion Matrix - Cluster {cluster_id} "
            f"(n={c_mask.sum()}, Tuned BAcc={c_bacc:.4f}) ---"
        )
        print(
            pd.DataFrame(
                confusion_matrix(
                    y_true_c, y_pred_c, labels=labels, normalize="true"
                ),
                index=[f"True_{i}" for i in labels],
                columns=[f"Pred_{i}" for i in labels],
            ).round(3),
            "\n",
        )

    log_experiment(
        model_type="MLPClassifier",
        preprocessing_tag=PREPROCESSING_TAG,
        val_bacc=nested_tuned_test_bacc,
        best_params={"epochs": final_epochs, **final_params},
    )

    # Refit scalers and model on the full dataset using the optimal epoch count
    final_scaler = StandardScaler()
    X_full_num = final_scaler.fit_transform(X_all[num_cols])

    if chl_cols:
        final_chl_scaler = StandardScaler()
        X_full_chl = np.nan_to_num(
            final_chl_scaler.fit_transform(X_all[chl_cols]), nan=0.0
        )
        X_full_mat = np.hstack([X_full_chl, X_full_num, X_all[binary_cols].values])
    else:
        final_chl_scaler = None
        X_full_mat = np.hstack([X_full_num, X_all[binary_cols].values])

    final_model = fit_mlp_fixed_epochs(
        final_params, X_full_mat, Y_all.values, n_epochs=final_epochs
    )

    model_artifact = {
        "model": final_model,
        "scaler": final_scaler,
        "chl_scaler": final_chl_scaler,
        "cols": chl_cols + num_cols + binary_cols,
        "num_cols": num_cols,
        "binary_cols": binary_cols,
        "chl_cols": chl_cols,
        "class_multipliers": final_multipliers,
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "wb") as f:
        pickle.dump(model_artifact, f)


if __name__ == "__main__":
    main()

    # python train_NN.py --data ../../data/classification_task2_train.csv --output ../best_model/model_NN.pkl