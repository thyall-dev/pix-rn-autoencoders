import numpy as np
import pandas as pd
from pix_rn import config
from pix_rn.evaluation import (
    comparar_detectores_espacial,
    comparar_detectores_temporal,
    exportar_resultados_app,
    gerar_tabela_concordancia,
    jaccard,
)
from pix_rn.features import construir_base_espacial, criar_atributos_unificados
from pix_rn.models import build_autoencoder, rodar_cenario_espacial, rodar_cenario_temporal


def _gerar_base_sintetica(n_muns: int = 12, n_meses: int = 16) -> pd.DataFrame:
    rng = np.random.RandomState(42)
    datas = pd.date_range("2024-01-01", periods=n_meses, freq="MS")
    rows = []
    for i in range(n_muns):
        cod = 2400100 + i
        for d in datas:
            rows.append({
                "cod_ibge": cod,
                "municipio_ibge": f"Mun_{i}",
                "microrregiao": "Micro_1",
                "data": d,
                "populacao": float(rng.randint(2000, 50000)),
                "pib_per_capita": float(rng.uniform(12000, 40000)),
                "densidade_demografica": float(rng.uniform(10, 500)),
                "qt_pagador_pf": float(rng.randint(1000, 5000)),
                "qt_recebedor_pf": float(rng.randint(1000, 5000)),
                "vl_pagador_pf": float(rng.uniform(1e5, 5e5)),
                "vl_recebedor_pf": float(rng.uniform(1e5, 5e5)),
                "qt_pagador_pj": float(rng.randint(100, 800)),
                "qt_recebedor_pj": float(rng.randint(100, 800)),
                "vl_pagador_pj": float(rng.uniform(5e4, 2e5)),
                "vl_recebedor_pj": float(rng.uniform(5e4, 2e5)),
            })
    return criar_atributos_unificados(pd.DataFrame(rows))


def test_jaccard():
    assert np.isclose(jaccard(np.array([True, True, False]), np.array([True, False, True])), 1 / 3)


def test_build_autoencoder_shape():
    model = build_autoencoder(input_dim=8, hidden_dim=8, encoding_dim=4)
    X = np.zeros((5, 8), dtype="float32")
    assert model.predict(X, verbose=0).shape == (5, 8)


def test_pipeline_espacial_temporal_e_exportacao(tmp_path, monkeypatch):
    # Reduz épocas para o teste rodar em poucos segundos
    monkeypatch.setitem(config.CONFIG["AE_SPATIAL"], "epochs", 2)
    monkeypatch.setitem(config.CONFIG["AE_TEMPORAL"], "epochs", 2)

    df_completo = _gerar_base_sintetica()
    df_esp_base = construir_base_espacial(df_completo, modo="pf")

    res_esp = rodar_cenario_espacial(df_esp_base, modo="pf")
    res_tmp = rodar_cenario_temporal(df_completo, modo="pf")

    assert "mse_ae" in res_esp["df"].columns
    assert "principal_variavel_erro" in res_esp["df"].columns
    assert "mse_temporal" in res_tmp["df"].columns

    tab = gerar_tabela_concordancia(res_esp["comp"], res_tmp["comp"], modo="pf")
    assert len(tab) == 2

    p_esp, p_tmp = exportar_resultados_app(res_esp["df"], res_tmp["df"], modo="pf", output_dir=tmp_path)
    assert p_esp.exists() and p_tmp.exists()