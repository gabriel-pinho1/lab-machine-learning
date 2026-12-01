from __future__ import annotations

import argparse
from pathlib import Path
import pickle

from aux import log_experiment, month_sine, read_table, trimester_sine, annual_harmonics, ui_split, cluster_ydoy_interactions
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, confusion_matrix
from sklearn.preprocessing import StandardScaler




def prepare_split(X: pd.DataFrame,Y: pd.Series,train_idx: np.ndarray,val_idx: np.ndarray,num_cols: list[str],binary_cols: list[str],):
  X_tr, Y_tr = X.iloc[train_idx].copy(), Y.iloc[train_idx].copy()
  X_val, Y_val = X.iloc[val_idx].copy(), Y.iloc[val_idx].copy()

  num_scaler = StandardScaler()
  X_tr_num = num_scaler.fit_transform(X_tr[num_cols])
  X_val_num = num_scaler.transform(X_val[num_cols])

  chl_cols = [c for c in ["CHL", "CHL_uncertainty"] if c in X_tr.columns]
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


def tune_hyperparameters(folds: list, param_grid: list):
  best_params, best_bacc_score, best_details = None, -1.0, {}

  for params in param_grid:
    fold_metrics = {}
    all_y_true, all_y_pred = [], []

    for year, X_tr, Y_tr, X_va, Y_va in folds:
      model = LogisticRegression(**params, max_iter=5000, random_state=42)
      model.fit(X_tr, Y_tr)

      y_pred = model.predict(X_va)
      all_y_true.append(Y_va)
      all_y_pred.append(y_pred)

      fold_metrics[year] = {
          "bacc": balanced_accuracy_score(Y_va, y_pred),
      }

    # Global Balanced Accuracy across all pooled validation years (all 4 classes present)
    pooled_bacc = balanced_accuracy_score(
        np.concatenate(all_y_true), np.concatenate(all_y_pred)
    )

    if pooled_bacc > best_bacc_score:
      best_bacc_score, best_params, best_details = pooled_bacc, params, fold_metrics

  return best_params, best_bacc_score, best_details


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()

    df = read_table(args.data)
    df = month_sine(df)
    df = trimester_sine(df)
    #df = SST_UI_SST_Square(df)
    #df = annual_harmonics(df)
    #df = cluster_season_interactions(df)
    #df = ui_split(df)
    

    for c in range(6):
        df[f"cluster_{c}"] = (df["spatial_cluster"] == c).astype(float)

    for s in ["Winter", "Spring", "Summer", "Fall"]:
        df[f"season_{s}"] = (df["Season"] == s).astype(float)

    doy = df["Date"].dt.dayofyear
    df["YDOY_sin"] = np.sin(2 * np.pi * doy / 365.25)
    Y_all = df["PN"]
    df_missing = [  c for c in df.columns if c.startswith(("CHL", "DIATO", "DINO", "HAPTO", "GREEN", "PROKAR", "PROCHLO", "MICRO", "NANO", "PICO" ))]
    cols_to_drop = ["Date", "PN", "Year", "Day", "Season", "spatial_cluster"] + df_missing
    X_all = df.drop(columns=[c for c in cols_to_drop if c in df.columns])
    
       
    years = df["Date"].dt.year.values

    PREPROCESSING_TAG = (
        "Drop CHL + drop Year + drop Day +Drop YDOY "
        "drop Season + replace Month + replace cluster + spline fitting sst"
        
    )

    binary_cols = [c for c in X_all.columns if c.startswith(("cluster_", "season_"))]
    num_cols = [
        c for c in X_all.columns if c not in binary_cols + ["CHL", "CHL_uncertainty"]
    ]

    # Defining the parameter grid
    param_grid = [
        {"penalty": pen, "solver": solv, "C": c, "class_weight": cw}
        for cw in [None, "balanced"]
        for c in np.logspace(-4, 2, 40)
        for pen, solv in [("l2", "lbfgs"), ("l1", "liblinear")]
    ] + [
        {"penalty": None, "solver": "lbfgs", "class_weight": cw}
        for cw in [None, "balanced"]
    ]

    # Inner loop tuning (cross validation)
    val_years = [2016,2017, 2018, 2019]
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

    best_params, mean_bacc, fold_metrics = tune_hyperparameters(
    inner_folds, param_grid)

    print("Cross Validation Best Results")
    print(f"Best Hyperparameters: {best_params}")
    for yr, metrics in fold_metrics.items():
        print(f"  Year {yr}: bacc = {metrics['bacc']:.4f} ")
    
  

    print(
        f"Validation average bacc:   {mean_bacc:.4f} (+/- {np.std([m['bacc'] for m in fold_metrics.values()]):.4f})\n"
       
    )

    all_y_true, all_y_pred = [], []
    for yr, X_tr, Y_tr, X_va, Y_va in inner_folds:
        oof_model = LogisticRegression(**best_params, max_iter=5000, random_state=42)
        oof_model.fit(X_tr, Y_tr)
        all_y_true.append(Y_va)
        all_y_pred.append(oof_model.predict(X_va))

    y_true_oof = np.concatenate(all_y_true)
    y_pred_oof = np.concatenate(all_y_pred)
    labels = [0, 1, 2, 3]

    print("--- Validation OOF Confusion Matrix (Counts) ---")
    print(pd.DataFrame(
        confusion_matrix(y_true_oof, y_pred_oof, labels=labels),
        index=[f"True_{i}" for i in labels],
        columns=[f"Pred_{i}" for i in labels],
    ))

    print("\n--- Validation OOF Confusion Matrix (Recall / Row-Normalized) ---")
    print(pd.DataFrame(
        confusion_matrix(y_true_oof, y_pred_oof, labels=labels, normalize="true"),
        index=[f"True_{i}" for i in labels],
        columns=[f"Pred_{i}" for i in labels],
    ).round(3), "\n")
    # -----------------------------------------------


    test_year = 2020
    X_tr_test, Y_tr_test, X_te, Y_te = prepare_split(
        X_all,
        Y_all,
        np.where(years < test_year)[0],
        np.where(years == test_year)[0],
        num_cols,
        binary_cols,
    )

    final_test_model = LogisticRegression(
        **best_params, max_iter=2000, random_state=42
    )
    final_test_model.fit(X_tr_test, Y_tr_test)
    test_bacc = balanced_accuracy_score(Y_te, final_test_model.predict(X_te))

    print(f"====== AVALIAÇÃO EXTERNA (TESTE {test_year}) ======")
    print(f"bacc Teste {test_year}: {test_bacc:.4f}")

    log_experiment(
        model_type="LogisticRegressor",
        preprocessing_tag=PREPROCESSING_TAG,
        val_bacc=mean_bacc,
        best_params=best_params,
    )

    # Refit scaler and model on the full dataset (including 2020) before saving
    X_full = X_all
    final_scaler = StandardScaler()
    X_full_mat = np.hstack(
        [final_scaler.fit_transform(X_full[num_cols]), X_full[binary_cols].values]
    )

    final_model = LogisticRegression(**best_params, max_iter=2000, random_state=42)
    final_model.fit(X_full_mat, Y_all.values)

    if best_params.get("penalty") == "l1":
        print("\n" + "="*50)
        print("Features kept by L1 penalization (if used)")
        print("="*50)
        
        feature_names = num_cols + binary_cols
        coefs = final_model.coef_[0]
        
    
        selected_features = [
            (name, coef) for name, coef in zip(feature_names, coefs) if coef != 0.0
        ]
        

        selected_features = sorted(selected_features, key=lambda x: abs(x[1]), reverse=True)
        
        print(f"Features originais fornecidas ao modelo: {len(feature_names)}")
        print(f"Features MANTIDAS (coeficiente != 0):    {len(selected_features)}")
        print("-" * 50)
        
        for name, coef in selected_features:
            # Mostra o nome e se tem impacto positivo ou negativo na deteção de PN
            print(f"  {name:<25} | Coef: {coef:>8.4f}")
        print("="*50 + "\n")



    # Save the fitted model, scaler, and column metadata
    model_artifact = {
        "model": final_model,
        "scaler": final_scaler,
        "cols": num_cols + binary_cols,
        "num_cols": num_cols,
        "binary_cols": binary_cols,
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "wb") as f:
        pickle.dump(model_artifact, f)


if __name__ == "__main__":
  main()

#python train_LR.py --data ../../data/classification_task2_train.csv --output ../best_model/model_LR.pkl