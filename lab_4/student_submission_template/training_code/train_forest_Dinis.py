from __future__ import annotations

import argparse
from pathlib import Path
import pickle
import time
import warnings

from aux import log_experiment, month_sine, read_table, trimester_sine
from joblib import Parallel, delayed
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import ParameterGrid

warnings.filterwarnings("ignore", message="y_pred contains classes not in y_true")


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # Cyclical calendar features
    df = month_sine(df)
    df = trimester_sine(df)

    doy = df["Date"].dt.dayofyear
    df["YDOY_sin"] = np.sin(2 * np.pi * doy / 365.25)
    df["YDOY_cos"] = np.cos(2 * np.pi * doy / 365.25)

    # One-hot encoding for spatial cluster and season
    for c in range(6):
        df[f"cluster_{c}"] = (df["spatial_cluster"] == c).astype(float)

    for s in ["Winter", "Spring", "Summer", "Fall"]:
        df[f"season_{s}"] = (df["Season"] == s).astype(float)

    # Satellite availability flags
    df["CHL_valid"] = df["CHL_lag0"].notna().astype(float)
    df["PHYTO_valid"] = df["DIATO_lag0"].notna().astype(float)

    # Biological variables (excluding NANO and PICO duplicates with r = 1.0)
    bio_vars = ["CHL", "DIATO", "DINO", "HAPTO", "GREEN", "PROKAR", "PROCHLO", "MICRO"]

    new_features = {}
    for var in bio_vars:
        cols_7 = [f"{var}_lag{i}" for i in range(8) if f"{var}_lag{i}" in df.columns]
        cols_15 = [f"{var}_lag{i}" for i in range(16) if f"{var}_lag{i}" in df.columns]
        cols_30 = [f"{var}_lag{i}" for i in range(31) if f"{var}_lag{i}" in df.columns]

        new_features[f"{var}_mean7"] = df[cols_7].mean(axis=1)
        new_features[f"{var}_mean15"] = df[cols_15].mean(axis=1)
        new_features[f"{var}_mean30"] = df[cols_30].mean(axis=1)

    chl_cols_30 = [f"CHL_lag{i}" for i in range(31) if f"CHL_lag{i}" in df.columns]
    phyto_cols_30 = [f"DIATO_lag{i}" for i in range(31) if f"DIATO_lag{i}" in df.columns]
    new_features["CHL_valid_count30"] = df[chl_cols_30].notna().sum(axis=1).astype(float)
    new_features["PHYTO_valid_count30"] = df[phyto_cols_30].notna().sum(axis=1).astype(float)

    # Physical and biological interaction features
    new_features["CHL_x_DIATO"] = new_features["CHL_mean7"] * new_features["DIATO_mean7"]
    if "SST_lag0" in df.columns and "SST_lag7" in df.columns:
        new_features["SST_diff_7"] = df["SST_lag0"] - df["SST_lag7"]
    ui_cols_15 = [f"UI_lag{i}" for i in range(16) if f"UI_lag{i}" in df.columns]
    if ui_cols_15:
        new_features["UI_sum_15"] = df[ui_cols_15].sum(axis=1)

    df = pd.concat([df, pd.DataFrame(new_features, index=df.index)], axis=1)

    # Drop uncertainties, duplicated NANO/PICO columns, and sparse biological lags > 0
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


def selection_metric(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    bacc = balanced_accuracy_score(y_true, y_pred)
    macro_f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)
    return 0.85 * bacc + 0.15 * macro_f1


def _tune_single_regime_vectorized(
    y_true: np.ndarray,
    scaled_probs: np.ndarray,
) -> np.ndarray:
    # Evaluates the 3D multiplier grid via NumPy broadcasting with asymmetric bounds
    class_masks = [y_true == c for c in range(4)]
    valid_classes = [c for c in range(4) if np.sum(class_masks[c]) > 0]

    # Asymmetric bounds:
    # - w1 [1.0, 6.0]: lifts Class 1 when present without suppressing it below 1.0
    # - w2 [0.85, 2.5]: revives Class 2 without flooding Class 0
    # - w3 [0.9, 3.0]: preserves bloom recall without saturating smaller clusters
    g1 = np.geomspace(1.0, 6.0, 12)
    g2 = np.geomspace(0.85, 2.5, 11)
    g3 = np.geomspace(0.9, 3.0, 11)
    w1_m, w2_m, w3_m = np.meshgrid(g1, g2, g3, indexing="ij")
    W_coarse = np.column_stack([
        np.ones(w1_m.size),
        w1_m.ravel(),
        w2_m.ravel(),
        w3_m.ravel(),
    ])

    preds_coarse = np.argmax(scaled_probs[:, None, :] * W_coarse[None, :, :], axis=2)
    recalls_coarse = np.array([
        (preds_coarse[class_masks[c]] == c).mean(axis=0)
        for c in valid_classes
    ])
    best_w = W_coarse[int(np.argmax(recalls_coarse.mean(axis=0)))]

    # Fine-tuning pass around the winning multipliers
    f1 = np.linspace(max(1.0, best_w[1] * 0.8), min(6.0, best_w[1] * 1.2), 9)
    f2 = np.linspace(max(0.85, best_w[2] * 0.85), min(2.5, best_w[2] * 1.15), 9)
    f3 = np.linspace(max(0.9, best_w[3] * 0.85), min(3.0, best_w[3] * 1.15), 9)
    fw1, fw2, fw3 = np.meshgrid(f1, f2, f3, indexing="ij")
    W_fine = np.column_stack([
        np.ones(fw1.size),
        fw1.ravel(),
        fw2.ravel(),
        fw3.ravel(),
    ])

    preds_fine = np.argmax(scaled_probs[:, None, :] * W_fine[None, :, :], axis=2)
    recalls_fine = np.array([
        (preds_fine[class_masks[c]] == c).mean(axis=0)
        for c in valid_classes
    ])
    return W_fine[int(np.argmax(recalls_fine.mean(axis=0)))]


def tune_rf_two_regimes_calibration(
    y_true: np.ndarray,
    clusters: np.ndarray,
    probs_rf: np.ndarray,
) -> tuple[float, np.ndarray, np.ndarray, float]:
    # Tunes power scaling (gamma) and separate multipliers for Calm [0, 5] vs Active [1, 2, 3, 4]
    calm_mask = np.isin(clusters, [0, 5])
    active_mask = ~calm_mask

    best_gamma = 0.75
    best_w_calm = np.array([1.0, 1.0, 1.0, 1.0])
    best_w_active = np.array([1.0, 1.0, 1.0, 1.0])
    best_bacc = -1.0

    for gamma in [0.6, 0.75, 0.9, 1.0]:
        scaled = np.power(np.clip(probs_rf, 1e-6, 1.0), gamma)

        w_calm = _tune_single_regime_vectorized(y_true[calm_mask], scaled[calm_mask])
        w_active = _tune_single_regime_vectorized(y_true[active_mask], scaled[active_mask])

        preds = np.zeros(len(y_true), dtype=int)
        preds[calm_mask] = np.argmax(scaled[calm_mask] * w_calm, axis=1)
        preds[active_mask] = np.argmax(scaled[active_mask] * w_active, axis=1)

        score = float(balanced_accuracy_score(y_true, preds))
        if score > best_bacc:
            best_bacc = score
            best_gamma = gamma
            best_w_calm = w_calm
            best_w_active = w_active

    return best_gamma, best_w_calm, best_w_active, best_bacc


def run_four_cluster_models(
    X_all: pd.DataFrame,
    Y_all: pd.Series,
    clusters_all: np.ndarray,
    custom_cv_splits: list,
    random_state: int = 42,
):
    specialist_groups = {
        "group_0": [0],
        "group_4": [4],
        "group_5": [5],
        "group_1_2_3": [1, 2, 3],
    }

    param_grid = list(
        ParameterGrid({
            "class_weight": ["balanced", "balanced_subsample"],
            "max_depth": [5, 8],
            "min_samples_leaf": [8, 10],
            "max_features": ["sqrt"],
        })
    )

    n_val_total = sum(len(val_idx) for _, val_idx in custom_cv_splits)
    y_true_oof = np.concatenate([Y_all.iloc[val_idx].values for _, val_idx in custom_cv_splits])
    probs_rf_oof = np.zeros((n_val_total, 4), dtype=float)

    val_offsets = []
    offset = 0
    for _, val_idx in custom_cv_splits:
        val_offsets.append((val_idx, offset))
        offset += len(val_idx)

    rf_cfgs = {}
    fitted_models = {}

    for group_name, c_list in specialist_groups.items():
        def _eval_group_cfg(cfg: dict):
            g_true, g_pred, g_probs, g_positions = [], [], [], []
            for (train_idx, _), (val_idx, start_pos) in zip(custom_cv_splits, val_offsets):
                tr_sub = train_idx[np.isin(clusters_all[train_idx], c_list)]
                va_sub_local = np.where(np.isin(clusters_all[val_idx], c_list))[0]
                va_sub = val_idx[va_sub_local]

                if len(va_sub) == 0:
                    continue

                clf = RandomForestClassifier(
                    n_estimators=350,
                    criterion="gini",
                    random_state=random_state,
                    n_jobs=1,
                    **cfg,
                )
                clf.fit(X_all.iloc[tr_sub], Y_all.iloc[tr_sub].values)

                sub_probs = clf.predict_proba(X_all.iloc[va_sub])
                aligned_probs = np.zeros((len(va_sub), 4), dtype=float)
                for cls_idx, cls_label in enumerate(clf.classes_):
                    aligned_probs[:, int(cls_label)] = sub_probs[:, cls_idx]

                g_true.append(Y_all.iloc[va_sub].values)
                g_pred.append(np.argmax(aligned_probs, axis=1))
                g_probs.append(aligned_probs)
                g_positions.append(start_pos + va_sub_local)

            y_t = np.concatenate(g_true)
            y_p = np.concatenate(g_pred)
            score = selection_metric(y_t, y_p)
            return score, cfg, np.concatenate(g_probs, axis=0), np.concatenate(g_positions)

        results = Parallel(n_jobs=-1)(delayed(_eval_group_cfg)(cfg) for cfg in param_grid)
        _, best_cfg, best_g_probs, best_g_pos = max(results, key=lambda r: r[0])

        rf_cfgs[group_name] = best_cfg
        probs_rf_oof[best_g_pos] = best_g_probs

        # Fit final specialist model on 100% of available data for this cluster group
        full_mask = np.isin(clusters_all, c_list)
        final_clf = RandomForestClassifier(
            n_estimators=400,
            criterion="gini",
            random_state=random_state,
            n_jobs=-1,
            **best_cfg,
        )
        final_clf.fit(X_all.iloc[full_mask], Y_all.iloc[full_mask].values)
        fitted_models[group_name] = {
            "clusters": c_list,
            "estimator": final_clf,
        }

    raw_bacc = float(balanced_accuracy_score(y_true_oof, np.argmax(probs_rf_oof, axis=1)))
    rf_artifact = {
        "mode": "rf_four_cluster_two_regimes",
        "models": fitted_models,
        "cols": list(X_all.columns),
    }
    return rf_artifact, rf_cfgs, y_true_oof, probs_rf_oof, raw_bacc


def print_cluster_confusion_matrices(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    clusters: np.ndarray,
) -> None:
    labels = [0, 1, 2, 3]
    specialist_groups = [
        ("Especialista Cluster 0 (Calmo)", [0]),
        ("Especialista Cluster 4 (Ativo/Blooms)", [4]),
        ("Especialista Cluster 5 (Transicao)", [5]),
        ("Especialista Clusters 1, 2, 3 (Agrupados)", [1, 2, 3]),
    ]

    print("\n" + "=" * 60)
    print("AVALIACAO DETALHADA POR ESPECIALISTA / CLUSTER (OOF)")
    print("=" * 60)

    for title, c_list in specialist_groups:
        mask = np.isin(clusters, c_list)
        if np.sum(mask) == 0:
            continue

        y_t_sub = y_true[mask]
        y_p_sub = y_pred[mask]
        support = {c: int(np.sum(y_t_sub == c)) for c in labels}
        group_bacc = balanced_accuracy_score(y_t_sub, y_p_sub)

        print(f"\n--- {title} | Total={np.sum(mask)} | BAcc={group_bacc:.4f} ---")
        print(f"Suporte real por classe: {support}")

        cm_norm = confusion_matrix(y_t_sub, y_p_sub, labels=labels, normalize="true")
        print(pd.DataFrame(
            cm_norm,
            index=[f"Real_{i}" for i in labels],
            columns=[f"Prev_{i}" for i in labels],
        ).round(3))


def main() -> None:
    t0 = time.time()
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()

    df = read_table(args.data)
    Y_all = df["PN"]
    clusters_all = df["spatial_cluster"].values
    X_all = engineer_features(df)

    cv_years = df["Date"].dt.year.values
    validation_years = [2016, 2018, 2019]
    custom_cv_splits = [
        (np.where(cv_years < yr)[0], np.where(cv_years == yr)[0])
        for yr in validation_years
    ]
    val_clusters_oof = np.concatenate([clusters_all[val_idx] for _, val_idx in custom_cv_splits])

    rf_artifact, rf_cfgs, y_true_oof, probs_rf_oof, raw_bacc = run_four_cluster_models(
        X_all, Y_all, clusters_all, custom_cv_splits
    )

    best_gamma, w_calm, w_active, tuned_bacc = tune_rf_two_regimes_calibration(
        y_true_oof, val_clusters_oof, probs_rf_oof
    )

    scaled_oof = np.power(np.clip(probs_rf_oof, 1e-6, 1.0), best_gamma)
    calm_mask = np.isin(val_clusters_oof, [0, 5])
    y_pred_tuned = np.zeros(len(y_true_oof), dtype=int)
    y_pred_tuned[calm_mask] = np.argmax(scaled_oof[calm_mask] * w_calm, axis=1)
    y_pred_tuned[~calm_mask] = np.argmax(scaled_oof[~calm_mask] * w_active, axis=1)

    print("=" * 60)
    print(f"Elapsed Time                       : {time.time() - t0:.1f}s")
    print(f"Gamma aprendido                    : {best_gamma:.2f}")
    print(f"BAcc Validacao sem calibracao      : {raw_bacc:.4f}")
    print(f"BAcc Validacao com calibracao      : {tuned_bacc:.4f}")
    print(f"Multiplicadores Calm [0, 5]        : {np.round(w_calm, 3)}")
    print(f"Multiplicadores Active [1, 2, 3, 4]: {np.round(w_active, 3)}")
    print("=" * 60)

    print("\nMatriz de Confusao Validacao RF 2-Regimes (Recall por classe):")
    labels = [0, 1, 2, 3]
    print(pd.DataFrame(
        confusion_matrix(y_true_oof, y_pred_tuned, labels=labels, normalize="true"),
        index=[f"Real_{i}" for i in labels],
        columns=[f"Prev_{i}" for i in labels],
    ).round(3), "\n")

    print_cluster_confusion_matrices(y_true_oof, y_pred_tuned, val_clusters_oof)

    rf_artifact["prob_gamma"] = best_gamma
    rf_artifact["multipliers_calm"] = w_calm
    rf_artifact["multipliers_active"] = w_active

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "wb") as f:
        pickle.dump(rf_artifact, f)

    PREPROCESSING_TAG = (
        f"Clean bio lag0 + rolling7_15_30 + physical interactions + 4 cluster specialists + "
        f"2-regime calibration (Calm[0,5] vs Active[1-4], gamma={best_gamma})"
    )
    log_experiment(
        model_type="RandomForestClassifier",
        preprocessing_tag=PREPROCESSING_TAG,
        val_bacc=tuned_bacc,
        best_params={
            "gamma": best_gamma,
            "multipliers_calm": [round(float(x), 4) for x in w_calm],
            "multipliers_active": [round(float(x), 4) for x in w_active],
            **rf_cfgs,
        },
    )


if __name__ == "__main__":
    main()
# python train_forest_Dinis.py --data ../../data/classification_task2_train.csv --output ../best_model/model_RF.pkl

# Lê os dados e o identificador do cluster e faz os splits por anos

# Constrói a matriz X_all com a engenharia de features
#  Month, Trimester e YDOY em sen e cos, one-hot encoding para os 6 clusters e 4 seasons
# e flagas binárias para a disponibilidade de dados de satélite (para as médias móveis)
# Calcula médias móveis de 7, 15 e 30 dias para as 8 variávies de fitoplancton, excluindo NANO e PICO porque 
# têm forte correlação linear 
# Conta o número de dias válidos nos últimos 30 para saber se faz sentido a média móvel
# Crias novas interações CHL x DIATO e SST_diff_7 e UI_sum_15
# Remove as incertezas e metade dos lags biológicos mas mantém os 46 lags do SST e UI (estão completos)

# Divide o modelo em 4 modelos separados:
# group_0 -> especialista no cluster 0
# group_4 -> especialista no cluster 4
# group_5 -> especialista no cluster 5
# group_1_2_3 -> especialista nos cluster 1, 2 e 3, juntos para existirem mais dados
# Para cada grupo são testadas várias combinações de features do Random Forest para maximizar 
# o critério de seleção (0.85 BAcc + 0.15 Macro_F1) (F1 penaliza falsos positivos)
# Os resultados das previsões nos anos de validação são juntos numa matriz com 4 colunas

# Treino final, onde cada modelo (agora com 400 árvores, para reduzir variância) é treinado com o set completo de dados

# IMPORTANTE: Cada árvore dá um vetor [P_1, P_2, P_3, P_4] e arg.max decide qual tem maior probabilidade e, portanto, a classe
# Para escolher os pesos finais, dividmos os modelos em 2 grupos:
# Cluster 0 e 5 -> Regime calmo
# Clusters 1, 2, 3 e 4 -> Regime Ativo
# É aplciada uma escala de potências para aproximar as probabilidades muitos baixas das classes raras (como a 1) às mais cimuns (como a 0)
# Depois, através de uma busca, são encontrados 2 sets de multiplicadores (um para cada grupo)
# com o formato [1.0, w1, w2, w3] com limites assimétricos para cada um, que maximizem
# BAcc em cada grupo

