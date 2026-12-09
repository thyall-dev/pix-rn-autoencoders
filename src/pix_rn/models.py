import warnings
import numpy as np
import pandas as pd
from sklearn.preprocessing import RobustScaler

from pix_rn.config import (
    COLS_LOG_ESPACIAL,
    CONFIG,
    FEATURES_ESPACIAIS,
    FEATURES_TEMPORAIS,
)
from pix_rn.evaluation import comparar_detectores_espacial, comparar_detectores_temporal


def build_autoencoder(
    input_dim: int,
    hidden_dim: int,
    encoding_dim: int,
    l2_reg: float = 1e-3,
    dropout: float = 0.1,
    lr: float = 1e-3,
):
    from tensorflow import keras
    from tensorflow.keras import layers, regularizers

    inp = keras.Input(shape=(input_dim,))
    x = layers.Dense(hidden_dim, activation="elu", kernel_regularizer=regularizers.l2(l2_reg))(inp)
    if dropout > 0:
        x = layers.Dropout(dropout)(x)
    bottleneck = layers.Dense(encoding_dim, activation="elu", name="bottleneck")(x)
    x = layers.Dense(hidden_dim, activation="elu", kernel_regularizer=regularizers.l2(l2_reg))(bottleneck)
    out = layers.Dense(input_dim, activation="linear")(x)

    model = keras.Model(inputs=inp, outputs=out)
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=lr), loss="mse")
    return model


def rodar_cenario_espacial(df_espacial_in: pd.DataFrame, modo: str = "pf") -> dict:
    import tensorflow as tf
    from tensorflow.keras import callbacks

    df_esp = df_espacial_in.copy().reset_index(drop=True)
    features = FEATURES_ESPACIAIS[modo]
    cols_log = COLS_LOG_ESPACIAL[modo]
    seed = CONFIG["SEED"]

    # Divisão 80/20 antes de ajustar mediana e RobustScaler (evita vazamento)
    idx_perm = np.random.RandomState(seed).permutation(len(df_esp))
    split_idx = int(0.8 * len(df_esp))
    train_idx, val_idx = idx_perm[:split_idx], idx_perm[split_idx:]

    X_raw = df_esp[features].copy()
    medianas_treino = X_raw.iloc[train_idx].median()
    X_raw = X_raw.fillna(medianas_treino)

    X_proc = X_raw.copy()
    for col in cols_log:
        X_proc[col] = np.log1p(np.maximum(X_proc[col], 0))

    scaler = RobustScaler()
    scaler.fit(X_proc.iloc[train_idx])
    X_scaled = scaler.transform(X_proc)

    X_train, X_val = X_scaled[train_idx], X_scaled[val_idx]

    cfg = CONFIG["AE_SPATIAL"]
    tf.keras.utils.set_random_seed(seed)
    model = build_autoencoder(
        input_dim=X_scaled.shape[1],
        hidden_dim=cfg["hidden_dim"],
        encoding_dim=cfg["encoding_dim"],
        l2_reg=cfg["l2_reg"],
        dropout=cfg["dropout"],
        lr=cfg["lr"],
    )

    es = callbacks.EarlyStopping(monitor="val_loss", patience=cfg["patience"], restore_best_weights=True)
    history = model.fit(
        X_train, X_train,
        validation_data=(X_val, X_val),
        epochs=cfg["epochs"],
        batch_size=cfg["batch_size"],
        callbacks=[es],
        verbose=0,
    )

    X_pred = model.predict(X_scaled, verbose=0)
    erros_quad = np.square(X_scaled - X_pred)
    mse = np.mean(erros_quad, axis=1)

    df_esp["mse_ae"] = mse
    df_esp["principal_variavel_erro"] = [features[i] for i in np.argmax(erros_quad, axis=1)]

    limiares = {p: float(np.percentile(mse, p)) for p in CONFIG["PERCENTIS_LIMIAR"]}
    for p, lim in limiares.items():
        df_esp[f"anomalia_p{str(p).replace('.', '_')}"] = df_esp["mse_ae"] > lim

    lim_p95 = limiares[CONFIG["PERCENTIL_PRINCIPAL"]]
    df_esp["classificacao_p95"] = np.where(df_esp["mse_ae"] > lim_p95, "Potencial Anomalia", "Normal")

    comp = comparar_detectores_espacial(X_scaled, df_esp["anomalia_p95_0"].values, contam=0.05, n_neighbors=15, seed=seed)
    df_esp["IF_anomalia"] = comp["IF"]
    df_esp["LOF_anomalia"] = comp["LOF"]
    df_esp["consenso_votos"] = comp["votos"]

    return {
        "df": df_esp,
        "model": model,
        "history": history.history,
        "limiares": limiares,
        "comp": comp,
    }


def rodar_cenario_temporal(df_completo: pd.DataFrame, modo: str = "pf") -> dict:
    import tensorflow as tf
    from tensorflow.keras import callbacks

    feats_nivel = FEATURES_TEMPORAIS[modo]["nivel"]
    feats_din = FEATURES_TEMPORAIS[modo]["dinamica"]
    feats_all = feats_nivel + feats_din
    seed = CONFIG["SEED"]

    df_temp = df_completo.dropna(subset=feats_all).sort_values(["data", "cod_ibge"]).reset_index(drop=True)

    datas_unicas = np.sort(df_temp["data"].unique())
    idx_corte = int(0.75 * len(datas_unicas))
    data_corte = datas_unicas[idx_corte]
    data_corte_val = datas_unicas[int(0.85 * idx_corte)]

    train_mask = df_temp["data"] < data_corte_val
    val_mask = (df_temp["data"] >= data_corte_val) & (df_temp["data"] < data_corte)
    test_mask = df_temp["data"] >= data_corte

    muns_total = set(df_temp["cod_ibge"].unique())
    muns_treino = set(df_temp.loc[train_mask, "cod_ibge"].unique())
    ausentes_treino = muns_total - muns_treino
    if ausentes_treino:
        warnings.warn(f"{len(ausentes_treino)} municípios sem registros no período de treino; usando estatística estadual como fallback.")

    df_scaled = df_temp[feats_all].copy()
    stats_mun = df_temp.loc[train_mask].groupby("cod_ibge")[feats_nivel].agg(["mean", "std"])
    media_global = df_temp.loc[train_mask, feats_nivel].mean()
    std_global = df_temp.loc[train_mask, feats_nivel].std().replace(0, 1.0)

    for col in feats_nivel:
        m_mean = df_temp["cod_ibge"].map(stats_mun[(col, "mean")]).fillna(media_global[col])
        m_std = df_temp["cod_ibge"].map(stats_mun[(col, "std")]).replace(0, np.nan).fillna(std_global[col])
        df_scaled[col] = ((df_temp[col] - m_mean) / m_std).clip(-6, 6)

    scaler_din = RobustScaler()
    scaler_din.fit(df_temp.loc[train_mask, feats_din])
    df_scaled[feats_din] = scaler_din.transform(df_temp[feats_din])
    df_scaled[feats_din] = df_scaled[feats_din].clip(-6, 6)

    X_all = df_scaled.fillna(0.0).values
    X_train = X_all[train_mask]
    X_val = X_all[val_mask]

    cfg = CONFIG["AE_TEMPORAL"]
    tf.keras.utils.set_random_seed(seed)
    model = build_autoencoder(
        input_dim=X_all.shape[1],
        hidden_dim=cfg["hidden_dim"],
        encoding_dim=cfg["encoding_dim"],
        l2_reg=cfg["l2_reg"],
        dropout=cfg["dropout"],
        lr=cfg["lr"],
    )

    es = callbacks.EarlyStopping(monitor="val_loss", patience=cfg["patience"], restore_best_weights=True)
    history = model.fit(
        X_train, X_train,
        validation_data=(X_val, X_val),
        epochs=cfg["epochs"],
        batch_size=cfg["batch_size"],
        callbacks=[es],
        verbose=0,
    )

    X_pred = model.predict(X_all, verbose=0)
    df_temp["mse_temporal"] = np.mean(np.square(X_all - X_pred), axis=1)
    df_temp["particao"] = np.where(train_mask, "Treino", np.where(val_mask, "Validação", "Teste (Out-of-Sample)"))

    erros_hist = df_temp.loc[train_mask | val_mask, "mse_temporal"]
    limiares = {p: float(np.percentile(erros_hist, p)) for p in CONFIG["PERCENTIS_LIMIAR"]}
    lim_p95 = limiares[CONFIG["PERCENTIL_PRINCIPAL"]]

    df_temp["limiar_p95"] = lim_p95
    df_temp["anomalia_temporal"] = df_temp["mse_temporal"] > lim_p95
    df_temp["classificacao"] = np.where(df_temp["anomalia_temporal"], "Potencial Anomalia", "Comportamento Esperado")

    comp = comparar_detectores_temporal(X_train, X_all, df_temp["anomalia_temporal"].values, contam=0.05, n_neighbors=30, seed=seed)
    df_temp["IF_anomalia"] = comp["IF"]
    df_temp["LOF_anomalia"] = comp["LOF"]
    df_temp["consenso_votos"] = comp["votos"]

    return {
        "df": df_temp,
        "model": model,
        "history": history.history,
        "limiares": limiares,
        "data_corte": pd.Timestamp(data_corte),
        "comp": comp,
    }
