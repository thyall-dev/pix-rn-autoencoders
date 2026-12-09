import pandas as pd
import pytest
from pix_rn import data_loader
from pix_rn.data_loader import preparar_e_integrar_bases


def test_preparar_e_integrar_preserva_colunas_texto_e_filtra_uf_e_data():
    df_pix = pd.DataFrame([
        {
            "AnoMes": 202611, "Municipio_Ibge": 2408102, "Municipio": "NATAL",
            "Estado_Ibge": 24, "Estado": "RIO GRANDE DO NORTE",
            "Sigla_Regiao": "NE", "Regiao": "NORDESTE",
            "VL_PagadorPF": 1000.0, "QT_PagadorPF": 10,
            "VL_PagadorPJ": 500.0, "QT_PagadorPJ": 2,
            "VL_RecebedorPF": 1200.0, "QT_RecebedorPF": 12,
            "VL_RecebedorPJ": 400.0, "QT_RecebedorPJ": 3,
        },
        # Duplicata exata que deve ser removida
        {
            "AnoMes": 202611, "Municipio_Ibge": 2408102, "Municipio": "NATAL",
            "Estado_Ibge": 24, "Estado": "RIO GRANDE DO NORTE",
            "Sigla_Regiao": "NE", "Regiao": "NORDESTE",
            "VL_PagadorPF": 1000.0, "QT_PagadorPF": 10,
            "VL_PagadorPJ": 500.0, "QT_PagadorPJ": 2,
            "VL_RecebedorPF": 1200.0, "QT_RecebedorPF": 12,
            "VL_RecebedorPJ": 400.0, "QT_RecebedorPJ": 3,
        },
        # Mês incompleto (> 2026-11-01) que deve ser filtrado
        {
            "AnoMes": 202612, "Municipio_Ibge": 2408102, "Municipio": "NATAL",
            "Estado_Ibge": 24, "Estado": "RIO GRANDE DO NORTE",
            "Sigla_Regiao": "NE", "Regiao": "NORDESTE",
            "VL_PagadorPF": 50.0, "QT_PagadorPF": 1,
            "VL_PagadorPJ": 0.0, "QT_PagadorPJ": 0,
            "VL_RecebedorPF": 50.0, "QT_RecebedorPF": 1,
            "VL_RecebedorPJ": 0.0, "QT_RecebedorPJ": 0,
        },
        # Município de outra UF (SP = 35) que deve ser descartado
        {
            "AnoMes": 202611, "Municipio_Ibge": 3550308, "Municipio": "SAO PAULO",
            "Estado_Ibge": 35, "Estado": "SAO PAULO",
            "Sigla_Regiao": "SE", "Regiao": "SUDESTE",
            "VL_PagadorPF": 5000.0, "QT_PagadorPF": 50,
            "VL_PagadorPJ": 5000.0, "QT_PagadorPJ": 50,
            "VL_RecebedorPF": 5000.0, "QT_RecebedorPF": 50,
            "VL_RecebedorPJ": 5000.0, "QT_RecebedorPJ": 50,
        },
    ])

    df_ibge = pd.DataFrame([{
        "cod_ibge": 2408102, "municipio_ibge": "Natal",
        "microrregiao": "Natal", "mesorregiao": "Leste Potiguar",
        "populacao": 751300.0, "area_km2": 167.4,
        "densidade_demografica": 4488.0, "pib_mil_reais": 25000000.0,
        "pib_per_capita": 33275.6,
    }])

    res = preparar_e_integrar_bases(df_pix, df_ibge, data_maxima="2026-11-01")

    assert len(res) == 1
    assert res.loc[0, "sigla_regiao"] == "NE"
    assert res.loc[0, "regiao"] == "NORDESTE"
    assert res.loc[0, "cod_ibge"] == 2408102

def test_carregar_pix_bruto_sucesso_e_erro(tmp_path):
    csv_file = tmp_path / "pix.csv"
    csv_file.write_text("AnoMes;Municipio_Ibge\n202611;2408102\n", encoding="utf-8")

    df = data_loader.carregar_pix_bruto(csv_file)
    assert len(df) == 1

    with pytest.raises(FileNotFoundError):
        data_loader.carregar_pix_bruto(tmp_path / "nao_existe.csv")


def test_coletar_dados_ibge_usa_cache(tmp_path, monkeypatch):
    cache_file = tmp_path / "ibge_rn.csv"
    pd.DataFrame([{"cod_ibge": 2408102, "municipio_ibge": "Natal"}]).to_csv(cache_file, index=False)

    monkeypatch.setattr(data_loader, "DATA_PROCESSED_DIR", tmp_path)
    df = data_loader.coletar_dados_ibge_rn(usar_cache=True)
    assert len(df) == 1
    assert df.loc[0, "municipio_ibge"] == "Natal"