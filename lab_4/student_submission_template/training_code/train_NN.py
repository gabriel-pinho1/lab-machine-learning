from __future__ import annotations

import argparse
from pathlib import Path
import pickle

from aux import flag_chl, log_experiment, read_table, rolling_averages, missing_value_count
from joblib import Parallel, delayed
import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, confusion_matrix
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


def tune_class_multipliers_grid(y_true: np.ndarray, y_probs: np.ndarray) -> np.ndarray:
    masks = [y_true == c for c in range(4)]
    counts = [m.sum() for m in masks]

    def fast_bacc(preds: np.ndarray) -> float:
        return sum((preds[m] == c).sum() / counts[c] for c, m in enumerate(masks) if counts[c] > 0) / 4.0

    best_w = np.array([1.0, 1.0, 1.0, 1.0])
    best_score = fast_bacc(np.argmax(y_probs, axis=1))

    grid_1 = np.geomspace(0.5, 8.0, 15)
    for w1 in grid_1:
        for w2 in grid_1:
            for w3 in grid_1:
                w = np.array([1.0, w1, w2, w3])
                score = fast_bacc(np.argmax(y_probs * w, axis=1))
                if score > best_score:
                    best_score, best_w = score, w

    for w1 in np.linspace(best_w[1] * 0.65, best_w[1] * 1.35, 11):
        for w2 in np.linspace(best_w[2] * 0.65, best_w[2] * 1.35, 11):
            for w3 in np.linspace(best_w[3] * 0.65, best_w[3] * 1.35, 11):
                w = np.array([1.0, w1, w2, w3])
                score = fast_bacc(np.argmax(y_probs * w, axis=1))
                if score > best_score:
                    best_score, best_w = score, w

    return best_w


def _evaluate_params(params: dict, folds: list):
  oof_true, oof_probs, train_scores = [], [], {}

  for year, X_tr, Y_tr, X_va, Y_va in folds:
    model = MLPClassifier(**params, max_iter=20000, random_state=42)
    model.fit(X_tr, Y_tr)

    oof_true.append(Y_va)
    oof_probs.append(model.predict_proba(X_va))
    train_scores[year] = balanced_accuracy_score(Y_tr, model.predict(X_tr))

  y_true_oof = np.concatenate(oof_true)
  y_probs_oof = np.concatenate(oof_probs, axis=0)

  raw_oof_bacc = balanced_accuracy_score(y_true_oof, np.argmax(y_probs_oof, axis=1))
  multipliers = tune_class_multipliers_grid(y_true_oof, y_probs_oof)
  tuned_oof_bacc = balanced_accuracy_score(
      y_true_oof, np.argmax(y_probs_oof * multipliers, axis=1)
  )

  return (
      params,
      tuned_oof_bacc,
      {
          "raw_oof_bacc": raw_oof_bacc,
          "mean_train": np.mean(list(train_scores.values())),
          "multipliers": multipliers,
          "y_true_oof": y_true_oof,
          "y_probs_oof": y_probs_oof,
      },
  )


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
    if ("_uncertainty" in c )
    or (c.startswith(sat_prefixes) and "_lag" in c and not c.endswith(keep_lags) )
    ]
    

    Y_all = df["PN"]
    X_all = df.drop(
        columns=["Date", "PN", "Year", "Month", "Day", "Season", "spatial_cluster"] + noisy_cols
    )
    X_all = missing_value_count(X_all)
    years = df["Date"].dt.year.values

    PREPROCESSING_TAG = (
        "flag CHL + drop Year + drop Month + drop Day + "
        "replace Season + replace cluster + drop uncertainty   + rolling average 30 + rolling average 7 + early stopping"
        " missing value count"
    )

    sat_prefixes = (
        "CHL", "DIATO", "DINO", "HAPTO", "GREEN",
        "PROKAR", "PROCHLO", "MICRO", "NANO", "PICO",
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
            "early_stopping": [True]
        })
    )

    val_years = [2016, 2017, 2018, 2019]
    inner_folds = [
        (
            yr,
            *prepare_split(
                X_all,
                Y_all,
                np.where(years < yr)[0],
                np.where(years == yr)[0],
                num_cols,
                binary_cols,
            ),
        )
        for yr in val_years
    ]

    best_params, mean_val_bacc, best_details = tune_hyperparameters_nn(
        inner_folds, param_grid
    )
    best_multipliers = best_details["multipliers"]
    y_true_oof = best_details["y_true_oof"]
    y_pred_oof_tuned = np.argmax(best_details["y_probs_oof"] * best_multipliers, axis=1)
    labels = [0, 1, 2, 3]

    print("Cross Validation results")
    print(f"Best hyperparameters: {best_params}")
    print(f"Learned multipliers: {np.round(best_multipliers, 3)}")
    print(
        f"Average bacc training: {best_details['mean_train']:.4f} (to avoid"
        " memorization)"
    )
    print(f"Raw pooled validation bacc: {best_details['raw_oof_bacc']:.4f}")
    print(f"Tuned pooled validation bacc: {mean_val_bacc:.4f}")

    print("\n--- Validation OOF Confusion Matrix (Tuned Recall / Row-Normalized) ---")
    print(pd.DataFrame(
    confusion_matrix(y_true_oof, y_pred_oof_tuned, labels=labels, normalize="true"),
    index=[f"True_{i}" for i in labels],
    columns=[f"Pred_{i}" for i in labels],
    ).round(3), "\n")

    test_year = 2020
    X_tr_test, Y_tr_test, X_te, Y_te = prepare_split(
        X_all,
        Y_all,
        np.where(years < test_year)[0],
        np.where(years == test_year)[0],
        num_cols,
        binary_cols,
    )

    final_test_model = MLPClassifier(
        **best_params, max_iter=20000, random_state=42
    )
    final_test_model.fit(X_tr_test, Y_tr_test)
    probs_2020 = final_test_model.predict_proba(X_te)
    y_te_pred = np.argmax(probs_2020 * best_multipliers, axis=1)
    test_bacc = balanced_accuracy_score(Y_te, y_te_pred)

    print(f"\n Test year {test_year}")
    print(f"bacc Test {test_year}: {test_bacc:.4f}")

    log_experiment(
        model_type="MLPClassifier",
        preprocessing_tag=PREPROCESSING_TAG,
        val_bacc=mean_val_bacc,
        best_params=best_params,
    )

    # Refit scalers and model on the full dataset (including 2020) before saving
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

    final_model = MLPClassifier(**best_params, max_iter=20000, random_state=42)
    final_model.fit(X_full_mat, Y_all.values)

    model_artifact = {
        "model": final_model,
        "scaler": final_scaler,
        "chl_scaler": final_chl_scaler,
        "cols": chl_cols + num_cols + binary_cols,
        "num_cols": num_cols,
        "binary_cols": binary_cols,
        "chl_cols": chl_cols,
        "class_multipliers": best_multipliers,
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "wb") as f:
        pickle.dump(model_artifact, f)


if __name__ == "__main__":
    main()

    # python train_NN.py --data ../../data/classification_task2_train.csv --output ../best_model/model_NN.pkl