import numpy as np
import pandas as pd
import pytest
from pix_rn.features import construir_base_espacial, criar_atributos_unificados


def _sample_df():
    return pd.DataFrame([
        {
            "cod_ibge": 2408102, "municipio_ibge": "Natal", "microrregiao": "Natal",
            "data": pd.Timestamp("2025-01-01"), "populacao": 100.0,
            "pib_per_capita": 30000.0, "densidade_demografica": 4000.0,
            "qt_pagador_pf": 10.0, "qt_recebedor_pf": 10.0,
            "vl_pagador_pf": 1000.0, "vl_recebedor_pf": 2000.0,
            "qt_pagador_pj": 5.0, "qt_recebedor_pj": 5.0,
            "vl_pagador_pj": 500.0, "vl_recebedor_pj": 500.0,
        },
        # Buraco intencional em 2025-02-01!
        {
            "cod_ibge": 2408102, "municipio_ibge": "Natal", "microrregiao": "Natal",
            "data": pd.Timestamp("2025-03-01"), "populacao": 100.0,
            "pib_per_capita": 30000.0, "densidade_demografica": 4000.0,
            "qt_pagador_pf": 20.0, "qt_recebedor_pf": 20.0,
            "vl_pagador_pf": 2000.0, "vl_recebedor_pf": 4000.0,
            "qt_pagador_pj": 10.0, "qt_recebedor_pj": 10.0,
            "vl_pagador_pj": 1000.0, "vl_recebedor_pj": 1000.0,
        },
    ])


def test_criar_atributos_respeita_lacuna_mensal():
    res = criar_atributos_unificados(_sample_df())
    assert len(res) == 2

    # Como 2025-02-01 não existe, o lag1 de 2025-03-01 DEVE ser NaN (não pegar 2025-01-01)
    row_mar = res[res["data"] == pd.Timestamp("2025-03-01")].iloc[0]
    assert pd.isna(row_mar["vl_por_hab_lag1"])
    assert pd.isna(row_mar["vl_pf_por_hab_lag1"])
    # Já o lag2 de março deve bater com janeiro (vl_pf = 3000 / 100 = 30.0)
    assert np.isclose(row_mar["vl_pf_por_hab_lag2"], 30.0)


def test_construir_base_espacial_modos():
    df_feat = criar_atributos_unificados(_sample_df())
    esp_pf = construir_base_espacial(df_feat, modo="pf")
    esp_geral = construir_base_espacial(df_feat, modo="geral")

    assert "vl_pf_por_hab" in esp_pf.columns
    assert "prop_qt_pj" in esp_geral.columns
    assert len(esp_pf) == 1

def test_construir_base_espacial_modo_invalido():
    df_feat = criar_atributos_unificados(_sample_df())
    with pytest.raises(ValueError, match="Modo inválido"):
        construir_base_espacial(df_feat, modo="invalido")
