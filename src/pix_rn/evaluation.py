from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor

from pix_rn.config import DATA_PROCESSED_DIR


def jaccard(a: np.ndarray, b: np.ndarray) -> float:
    a_bool = np.asarray(a, dtype=bool)
    b_bool = np.asarray(b, dtype=bool)
    union = np.logical_or(a_bool, b_bool).sum()
    return float(np.logical_and(a_bool, b_bool).sum() / union) if union > 0 else 0.0


def comparar_detectores_espacial(
    X: np.ndarray,
    flag_ae: np.ndarray,
    contam: float = 0.05,
    n_neighbors: int = 15,
    seed: int = 42,
) -> pd.DataFrame:
    iso = IsolationForest(n_estimators=200, contamination=contam, random_state=seed)
    pred_iso = iso.fit_predict(X) == -1
    score_iso = -iso.score_samples(X)

    lof = LocalOutlierFactor(n_neighbors=min(n_neighbors, len(X) - 1), contamination=contam)
    pred_lof = lof.fit_predict(X) == -1
    score_lof = -lof.negative_outlier_factor_

    df_comp = pd.DataFrame({
        "AE": np.asarray(flag_ae, dtype=bool),
        "IF": pred_iso,
        "LOF": pred_lof,
        "score_if": score_iso,
        "score_lof": score_lof,
    })
    df_comp["votos"] = df_comp[["AE", "IF", "LOF"]].sum(axis=1)
    return df_comp


def comparar_detectores_temporal(
    X_train: np.ndarray,
    X_all: np.ndarray,
    flag_ae: np.ndarray,
    contam: float = 0.05,
    n_neighbors: int = 30,
    seed: int = 42,
) -> pd.DataFrame:
    """Ajusta IF e LOF (novelty=True) APENAS no treino histórico para comparação justa."""
    iso = IsolationForest(n_estimators=200, contamination=contam, random_state=seed)
    iso.fit(X_train)
    pred_iso = iso.predict(X_all) == -1
    score_iso = -iso.score_samples(X_all)

    lof = LocalOutlierFactor(
        n_neighbors=min(n_neighbors, len(X_train) - 1),
        contamination=contam,
        novelty=True,
    )
    lof.fit(X_train)
    pred_lof = lof.predict(X_all) == -1
    score_lof = -lof.score_samples(X_all)

    df_comp = pd.DataFrame({
        "AE": np.asarray(flag_ae, dtype=bool),
        "IF": pred_iso,
        "LOF": pred_lof,
        "score_if": score_iso,
        "score_lof": score_lof,
    })
    df_comp["votos"] = df_comp[["AE", "IF", "LOF"]].sum(axis=1)
    return df_comp


def gerar_tabela_concordancia(comp_esp: pd.DataFrame, comp_tmp: pd.DataFrame, modo: str) -> pd.DataFrame:
    label = "Pessoa Física (PF)" if modo == "pf" else "Geral (PF + PJ)"
    return pd.DataFrame([
        {
            "Recorte": label,
            "Cenário": f"Espacial ({len(comp_esp)} municípios)",
            "Anomalias AE": int(comp_esp["AE"].sum()),
            "Anomalias IF": int(comp_esp["IF"].sum()),
            "Anomalias LOF": int(comp_esp["LOF"].sum()),
            "Consenso (>= 2)": int((comp_esp["votos"] >= 2).sum()),
            "Unanimidade (3)": int((comp_esp["votos"] == 3).sum()),
            "Jaccard (AE vs IF)": round(jaccard(comp_esp["AE"], comp_esp["IF"]), 3),
            "Jaccard (AE vs LOF)": round(jaccard(comp_esp["AE"], comp_esp["LOF"]), 3),
        },
        {
            "Recorte": label,
            "Cenário": f"Temporal ({len(comp_tmp):,} mun-mês)",
            "Anomalias AE": int(comp_tmp["AE"].sum()),
            "Anomalias IF": int(comp_tmp["IF"].sum()),
            "Anomalias LOF": int(comp_tmp["LOF"].sum()),
            "Consenso (>= 2)": int((comp_tmp["votos"] >= 2).sum()),
            "Unanimidade (3)": int((comp_tmp["votos"] == 3).sum()),
            "Jaccard (AE vs IF)": round(jaccard(comp_tmp["AE"], comp_tmp["IF"]), 3),
            "Jaccard (AE vs LOF)": round(jaccard(comp_tmp["AE"], comp_tmp["LOF"]), 3),
        },
    ])


def exportar_resultados_app(
    df_espacial: pd.DataFrame,
    df_temporal: pd.DataFrame,
    modo: str,
    output_dir: Path | None = None,
) -> tuple[Path, Path]:
    out = Path(output_dir or DATA_PROCESSED_DIR)
    out.mkdir(parents=True, exist_ok=True)

    path_esp = out / f"dados_espacial_{modo}.csv"
    df_espacial.to_csv(path_esp, index=False, encoding="utf-8-sig")

    vl_col = "vl_pf_por_hab" if modo == "pf" else "vl_por_hab"
    var_col = "var_mensal_vl_pf" if modo == "pf" else "var_mensal_vl"
    cols_tmp = [
        "cod_ibge", "municipio_ibge", "data", "particao",
        "mse_temporal", "limiar_p95", "anomalia_temporal",
        vl_col, var_col, "consenso_votos",
    ]
    cols_exist = [c for c in cols_tmp if c in df_temporal.columns]
    path_tmp = out / f"dados_temporal_{modo}.csv"
    df_temporal[cols_exist].to_csv(path_tmp, index=False, encoding="utf-8-sig")
    return path_esp, path_tmp
