import numpy as np
import pandas as pd


def criar_atributos_unificados(df_in: pd.DataFrame) -> pd.DataFrame:
    df = df_in.sort_values(["cod_ibge", "data"]).copy()

    # 1. Totais PF, PJ e Geral
    df["qt_pf"] = df[["qt_pagador_pf", "qt_recebedor_pf"]].sum(axis=1, min_count=1)
    df["vl_pf"] = df[["vl_pagador_pf", "vl_recebedor_pf"]].sum(axis=1, min_count=1)
    df["qt_pj"] = df[["qt_pagador_pj", "qt_recebedor_pj"]].sum(axis=1, min_count=1)
    df["vl_pj"] = df[["vl_pagador_pj", "vl_recebedor_pj"]].sum(axis=1, min_count=1)

    df["qt_total"] = df[["qt_pf", "qt_pj"]].sum(axis=1, min_count=1)
    df["vl_total"] = df[["vl_pf", "vl_pj"]].sum(axis=1, min_count=1)

    # 2. Indicadores relativos e per capita (Geral e PF)
    pop = df["populacao"].replace(0, np.nan)
    qt_tot = df["qt_total"].replace(0, np.nan)
    qt_pf = df["qt_pf"].replace(0, np.nan)

    # Geral (PF + PJ)
    df["qt_por_hab"] = df["qt_total"] / pop
    df["vl_por_hab"] = df["vl_total"] / pop
    df["ticket_medio"] = df["vl_total"] / qt_tot
    df["prop_qt_pj"] = df["qt_pj"] / qt_tot
    df["razao_recebedor_pagador_vl"] = (
        (df["vl_recebedor_pf"] + df["vl_recebedor_pj"])
        / (df["vl_pagador_pf"] + df["vl_pagador_pj"]).replace(0, np.nan)
    )

    # Pessoa Física (PF)
    df["qt_pf_por_hab"] = df["qt_pf"] / pop
    df["vl_pf_por_hab"] = df["vl_pf"] / pop
    df["ticket_medio_pf"] = df["vl_pf"] / qt_pf
    df["prop_pagador_pf"] = df["qt_pagador_pf"] / qt_pf
    df["razao_recebedor_pagador_pf"] = (
        df["vl_recebedor_pf"] / df["vl_pagador_pf"].replace(0, np.nan)
    )

    # 3. Grade mensal contínua por município antes de calcular lags/rolling
    grupos_proc = []
    for _, grupo in df.groupby("cod_ibge", sort=False):
        idx_full = pd.date_range(grupo["data"].min(), grupo["data"].max(), freq="MS")
        g = grupo.set_index("data").reindex(idx_full)
        g.index.name = "data"

        # Lags e médias móveis (Geral)
        g["qt_por_hab_lag1"] = g["qt_por_hab"].shift(1)
        g["vl_por_hab_lag1"] = g["vl_por_hab"].shift(1)
        g["vl_por_hab_lag2"] = g["vl_por_hab"].shift(2)
        g["var_mensal_qt"] = g["qt_total"].pct_change(1, fill_method=None)
        g["var_mensal_vl"] = g["vl_total"].pct_change(1, fill_method=None)
        g["mm3_vl_por_hab"] = g["vl_por_hab"].rolling(3, min_periods=2).mean()
        g["desvio_mm3_vl"] = (g["vl_por_hab"] - g["mm3_vl_por_hab"]) / g["mm3_vl_por_hab"].replace(0, np.nan)

        # Lags e médias móveis (PF)
        g["qt_pf_por_hab_lag1"] = g["qt_pf_por_hab"].shift(1)
        g["vl_pf_por_hab_lag1"] = g["vl_pf_por_hab"].shift(1)
        g["vl_pf_por_hab_lag2"] = g["vl_pf_por_hab"].shift(2)
        g["var_mensal_qt_pf"] = g["qt_pf"].pct_change(1, fill_method=None)
        g["var_mensal_vl_pf"] = g["vl_pf"].pct_change(1, fill_method=None)
        g["mm3_vl_pf_por_hab"] = g["vl_pf_por_hab"].rolling(3, min_periods=2).mean()
        g["desvio_mm3_vl_pf"] = (g["vl_pf_por_hab"] - g["mm3_vl_pf_por_hab"]) / g["mm3_vl_pf_por_hab"].replace(0, np.nan)

        grupos_proc.append(g.dropna(subset=["cod_ibge"]).reset_index())

    df = pd.concat(grupos_proc, ignore_index=True)
    df["cod_ibge"] = df["cod_ibge"].astype(int)

    # Sazonalidade cíclica
    df["mes"] = df["data"].dt.month
    df["ano"] = df["data"].dt.year
    df["mes_sin"] = np.sin(2 * np.pi * df["mes"] / 12.0)
    df["mes_cos"] = np.cos(2 * np.pi * df["mes"] / 12.0)

    return df.replace([np.inf, -np.inf], np.nan).reset_index(drop=True)


def construir_base_espacial(df_completo: pd.DataFrame, modo: str = "pf", janela_meses: int = 12) -> pd.DataFrame:
    data_max = df_completo["data"].max()
    data_ini = data_max - pd.DateOffset(months=janela_meses - 1)
    df_jan = df_completo[df_completo["data"] >= data_ini].copy()

    if modo == "geral":
        df_esp = df_jan.groupby(["cod_ibge", "municipio_ibge", "microrregiao"], as_index=False).agg(
            populacao=("populacao", "first"),
            pib_per_capita=("pib_per_capita", "first"),
            densidade_demografica=("densidade_demografica", "first"),
            qt_por_hab=("qt_por_hab", "mean"),
            vl_por_hab=("vl_por_hab", "mean"),
            ticket_medio=("ticket_medio", "mean"),
            prop_qt_pj=("prop_qt_pj", "mean"),
            razao_recebedor_pagador_vl=("razao_recebedor_pagador_vl", "mean"),
            std_vl_mensal=("vl_por_hab", "std"),
        )
        df_esp["cv_vl_mensal"] = df_esp["std_vl_mensal"] / df_esp["vl_por_hab"].replace(0, np.nan)
    elif modo == "pf":
        df_esp = df_jan.groupby(["cod_ibge", "municipio_ibge", "microrregiao"], as_index=False).agg(
            populacao=("populacao", "first"),
            pib_per_capita=("pib_per_capita", "first"),
            densidade_demografica=("densidade_demografica", "first"),
            qt_pf_por_hab=("qt_pf_por_hab", "mean"),
            vl_pf_por_hab=("vl_pf_por_hab", "mean"),
            ticket_medio_pf=("ticket_medio_pf", "mean"),
            razao_recebedor_pagador_pf=("razao_recebedor_pagador_pf", "mean"),
            prop_pagador_pf=("prop_pagador_pf", "mean"),
            std_vl_pf_mensal=("vl_pf_por_hab", "std"),
        )
        df_esp["cv_vl_pf_mensal"] = df_esp["std_vl_pf_mensal"] / df_esp["vl_pf_por_hab"].replace(0, np.nan)
    else:
        raise ValueError(f"Modo inválido: {modo}. Use 'geral' ou 'pf'.")

    return df_esp.replace([np.inf, -np.inf], np.nan)
