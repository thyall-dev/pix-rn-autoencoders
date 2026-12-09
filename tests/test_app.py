import pandas as pd
from fastapi.testclient import TestClient
from app import main as app_main


def test_endpoints_completos(tmp_path, monkeypatch):
    pd.DataFrame([
        {
            "cod_ibge": 2408102, "municipio_ibge": "Natal", "microrregiao": "Natal",
            "populacao": 751300.0, "pib_per_capita": 33000.0,
            "vl_pf_por_hab": 8000.0, "qt_pf_por_hab": 50.0, "ticket_medio_pf": 160.0,
            "mse_ae": 1.2, "principal_variavel_erro": "densidade_demografica", "consenso_votos": 3,
        },
        {
            "cod_ibge": 2408003, "municipio_ibge": "Mossoró", "microrregiao": "Mossoró",
            "populacao": 264577.0, "pib_per_capita": 28000.0,
            "vl_pf_por_hab": 6500.0, "qt_pf_por_hab": 45.0, "ticket_medio_pf": 144.0,
            "mse_ae": 0.1, "principal_variavel_erro": "ticket_medio_pf", "consenso_votos": 0,
        },
    ]).to_csv(tmp_path / "dados_espacial_pf.csv", index=False)

    pd.DataFrame([
        {
            "cod_ibge": 2408102, "municipio_ibge": "Natal", "data": "2025-11-01",
            "mse_temporal": 0.45, "limiar_p95": 0.40, "anomalia_temporal": True,
            "vl_pf_por_hab": 8200.0,
        }
    ]).to_csv(tmp_path / "dados_temporal_pf.csv", index=False)

    monkeypatch.setattr(app_main, "DADOS_DIR", tmp_path)
    monkeypatch.setitem(app_main.GEO_CACHE, "rn", {"type": "FeatureCollection", "features": []})
    client = TestClient(app_main.app)

    assert client.get("/").status_code == 200
    assert client.get("/geo/rn").status_code == 200

    # Espacial OK e 404
    r_esp = client.get("/api/espacial?modo=pf&percentil=95")
    assert r_esp.status_code == 200
    assert r_esp.json()["qtd_outliers"] == 1
    assert client.get("/api/espacial?modo=geral").status_code == 404

    # Temporal OK e município inexistente
    r_tmp = client.get("/api/temporal/2408102?modo=pf")
    assert r_tmp.status_code == 200
    assert len(r_tmp.json()["serie"]) == 1
    assert client.get("/api/temporal/9999999?modo=pf").json()["serie"] == []