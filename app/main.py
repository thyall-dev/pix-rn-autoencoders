from pathlib import Path
import numpy as np
import pandas as pd
import requests
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse

app = FastAPI(title="Pix RN - Detecção de Anomalias")

APP_DIR = Path(__file__).resolve().parent
DADOS_DIR = APP_DIR.parent / "data" / "processed"
GEO_CACHE = {}


def _carregar_df(nome: str) -> pd.DataFrame | None:
    path = DADOS_DIR / nome
    if not path.exists():
        return None
    df = pd.read_csv(path)
    df["cod_ibge"] = df["cod_ibge"].astype(str)
    return df


@app.get("/", response_class=HTMLResponse)
def home():
    return (APP_DIR / "index.html").read_text(encoding="utf-8")


@app.get("/geo/rn")
def geo_rn():
    if "rn" not in GEO_CACHE:
        url = (
            "https://servicodados.ibge.gov.br/api/v3/malhas/estados/24"
            "?formato=application/vnd.geo+json&qualidade=minima&intrarregiao=municipio"
        )
        r = requests.get(url, timeout=30)
        r.raise_for_status()
        GEO_CACHE["rn"] = r.json()
    return GEO_CACHE["rn"]


@app.get("/api/espacial")
def api_espacial(modo: str = "pf", percentil: float = 95.0):
    df = _carregar_df(f"dados_espacial_{modo}.csv")
    if df is None:
        raise HTTPException(404, f"Execute o notebook primeiro para gerar dados_espacial_{modo}.csv.")

    limiar = float(np.percentile(df["mse_ae"], percentil))
    df["is_outlier"] = df["mse_ae"] > limiar

    vl_col = "vl_pf_por_hab" if modo == "pf" else "vl_por_hab"
    qt_col = "qt_pf_por_hab" if modo == "pf" else "qt_por_hab"
    tk_col = "ticket_medio_pf" if modo == "pf" else "ticket_medio"

    municipios = {}
    for _, r in df.iterrows():
        municipios[r["cod_ibge"]] = {
            "cod_ibge": r["cod_ibge"],
            "nome": r["municipio_ibge"],
            "microrregiao": r.get("microrregiao", ""),
            "populacao": float(r["populacao"]),
            "pib_per_capita": float(r["pib_per_capita"]),
            "vl_por_hab": float(r[vl_col]),
            "qt_por_hab": float(r[qt_col]),
            "ticket_medio": float(r[tk_col]),
            "mse_ae": float(r["mse_ae"]),
            "principal_variavel_erro": str(r["principal_variavel_erro"]),
            "is_outlier": bool(r["is_outlier"]),
            "consenso_votos": int(r.get("consenso_votos", 0)),
        }

    return {
        "modo": modo,
        "percentil": percentil,
        "limiar": limiar,
        "total": len(df),
        "qtd_outliers": int(df["is_outlier"].sum()),
        "qtd_consenso": int((df.get("consenso_votos", 0) >= 2).sum()),
        "municipios": municipios,
    }


@app.get("/api/temporal/{cod_ibge}")
def api_temporal(cod_ibge: str, modo: str = "pf"):
    df = _carregar_df(f"dados_temporal_{modo}.csv")
    if df is None:
        return {"serie": [], "limiar": 0}

    sub = df[df["cod_ibge"] == str(cod_ibge)].sort_values("data")
    if sub.empty:
        return {"serie": [], "limiar": 0}

    vl_col = "vl_pf_por_hab" if modo == "pf" else "vl_por_hab"
    limiar = float(sub["limiar_p95"].iloc[0])

    serie = [
        {
            "data": str(r["data"])[:7],
            "mse": round(float(r["mse_temporal"]), 4),
            "anomalia": bool(r["anomalia_temporal"]),
            "vl_hab": round(float(r[vl_col]), 2),
        }
        for _, r in sub.iterrows()
    ]
    return {"cod_ibge": cod_ibge, "limiar": limiar, "serie": serie}
