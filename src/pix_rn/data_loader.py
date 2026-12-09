import time
from pathlib import Path
import numpy as np
import pandas as pd
import requests

from pix_rn.config import CONFIG, DATA_PROCESSED_DIR


def request_json_with_retry(url: str, retries: int = 3, timeout: int = 45):
    headers = {"Accept": "application/json", "User-Agent": "PesquisaAcademica-PixRN/1.0"}
    for attempt in range(1, retries + 1):
        try:
            resp = requests.get(url, headers=headers, timeout=timeout)
            resp.raise_for_status()
            return resp.json()
        except Exception as exc:
            if attempt == retries:
                raise RuntimeError(f"Falha ao acessar {url} após {retries} tentativas: {exc}") from exc
            time.sleep(2 * attempt)


def carregar_pix_bruto(csv_path: Path | str | None = None) -> pd.DataFrame:
    path = Path(csv_path or CONFIG["PIX_CSV_PATH"])
    if not path.exists():
        raise FileNotFoundError(
            f"Arquivo de dados do Pix não encontrado em: {path}. "
            "Coloque 'historico_pix_rn.csv' na pasta data/raw/."
        )
    return pd.read_csv(path, sep=";")


def coletar_dados_ibge_rn(usar_cache: bool = True) -> pd.DataFrame:
    DATA_PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    cache_path = DATA_PROCESSED_DIR / "ibge_rn.csv"
    if usar_cache and cache_path.exists():
        return pd.read_csv(cache_path)

    url_loc = f"https://servicodados.ibge.gov.br/api/v1/localidades/estados/{CONFIG['UF_CODIGO']}/municipios"
    loc_json = request_json_with_retry(url_loc)
    df_mun = pd.DataFrame([
        {
            "cod_ibge": int(m["id"]),
            "municipio_ibge": m["nome"],
            "microrregiao": m["microrregiao"]["nome"],
            "mesorregiao": m["microrregiao"]["mesorregiao"]["nome"],
        }
        for m in loc_json
    ]).sort_values("cod_ibge").reset_index(drop=True)

    lista_codigos = ",".join(df_mun["cod_ibge"].astype(str))

    def extrair_sidra(tabela: int, variavel: int, col_nome: str, periodos: list[str]) -> pd.DataFrame:
        for periodo in periodos:
            url = (
                f"https://servicodados.ibge.gov.br/api/v3/agregados/{tabela}/"
                f"periodos/{periodo}/variaveis/{variavel}?localidades=N6[{lista_codigos}]"
            )
            try:
                data = request_json_with_retry(url, retries=2)
                series = data[0]["resultados"][0]["series"]
                registros = []
                for s in series:
                    cod = int(s["localidade"]["id"])
                    val_str = next(iter(s["serie"].values()))
                    val = float(val_str) if val_str not in (None, "", "-", "...", "X") else np.nan
                    registros.append({"cod_ibge": cod, col_nome: val})
                df_res = pd.DataFrame(registros)
                if df_res[col_nome].notna().sum() > 0:
                    return df_res
            except Exception:
                continue
        raise RuntimeError(f"Falha ao obter SIDRA Tabela {tabela} / Var {variavel}.")

    df_pop = extrair_sidra(4709, 93, "populacao", ["2022", "last%201"])
    df_area = extrair_sidra(4714, 6318, "area_km2", ["2022", "last%201"])
    df_dens = extrair_sidra(4714, 614, "densidade_demografica", ["2022", "last%201"])
    df_pib = extrair_sidra(5938, 37, "pib_mil_reais", ["2023", "2022", "2021"])

    df_ibge = (
        df_mun.merge(df_pop, on="cod_ibge", how="left")
        .merge(df_area, on="cod_ibge", how="left")
        .merge(df_dens, on="cod_ibge", how="left")
        .merge(df_pib, on="cod_ibge", how="left")
    )
    df_ibge["pib_per_capita"] = (df_ibge["pib_mil_reais"] * 1000.0) / df_ibge["populacao"]
    df_ibge.to_csv(cache_path, index=False, encoding="utf-8-sig")
    return df_ibge


def preparar_e_integrar_bases(
    df_pix_bruto: pd.DataFrame,
    df_ibge: pd.DataFrame,
    data_maxima: str | None = None,
) -> pd.DataFrame:
    df = df_pix_bruto.copy()

    mapa = {
        "AnoMes": "ano_mes",
        "Municipio_Ibge": "cod_ibge",
        "Municipio": "municipio_bcb",
        "Estado_Ibge": "estado_ibge",
        "Estado": "estado",
        "Sigla_Regiao": "sigla_regiao",
        "Regiao": "regiao",
        "VL_PagadorPF": "vl_pagador_pf",
        "QT_PagadorPF": "qt_pagador_pf",
        "VL_PagadorPJ": "vl_pagador_pj",
        "QT_PagadorPJ": "qt_pagador_pj",
        "VL_RecebedorPF": "vl_recebedor_pf",
        "QT_RecebedorPF": "qt_recebedor_pf",
        "VL_RecebedorPJ": "vl_recebedor_pj",
        "QT_RecebedorPJ": "qt_recebedor_pj",
        "QT_PES_PagadorPF": "qt_pes_pagador_pf",
        "QT_PES_PagadorPJ": "qt_pes_pagador_pj",
        "QT_PES_RecebedorPF": "qt_pes_recebedor_pf",
        "QT_PES_RecebedorPJ": "qt_pes_recebedor_pj",
    }
    df = df.rename(columns={k: v for k, v in mapa.items() if k in df.columns})

    df["cod_ibge"] = pd.to_numeric(df["cod_ibge"], errors="coerce")
    df = df.dropna(subset=["cod_ibge"]).copy()
    df["cod_ibge"] = df["cod_ibge"].astype(int)
    df = df[(df["cod_ibge"] >= 2400000) & (df["cod_ibge"] <= 2499999)].copy()

    df["data"] = pd.to_datetime(df["ano_mes"].astype(str).str.strip(), format="%Y%m", errors="coerce")
    df = df.dropna(subset=["data"]).copy()

    limite_data = data_maxima if data_maxima is not None else CONFIG.get("DATA_MAXIMA")
    if limite_data:
        df = df[df["data"] <= pd.Timestamp(limite_data)].copy()

    cols_nao_num = {
        "ano_mes", "cod_ibge", "municipio_bcb", "estado_ibge",
        "estado", "sigla_regiao", "regiao", "data",
    }
    for col in [c for c in df.columns if c not in cols_nao_num]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.drop_duplicates(subset=["cod_ibge", "data"], keep="first")
    df = df.sort_values(["cod_ibge", "data"]).reset_index(drop=True)

    return df.merge(df_ibge, on="cod_ibge", how="inner")
