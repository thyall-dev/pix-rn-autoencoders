from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[2]
DATA_RAW_DIR = BASE_DIR / "data" / "raw"
DATA_PROCESSED_DIR = BASE_DIR / "data" / "processed"

CONFIG = {
    "SEED": 42,
    "UF_CODIGO": 24,
    "UF_SIGLA": "RN",
    "UF_NOME": "Rio Grande do Norte",
    "TOTAL_MUNICIPIOS_RN": 167,
    "PIX_CSV_PATH": DATA_RAW_DIR / "historico_pix_rn.csv",
    "DATA_MAXIMA": "2026-11-01",
    "PERCENTIS_LIMIAR": [95.0, 97.5, 99.0],
    "PERCENTIL_PRINCIPAL": 95.0,
    "DESTAQUE_MUNICIPIOS": ["Natal", "Mossoró", "Parnamirim"],
    "AE_SPATIAL": {
        "encoding_dim": 4,
        "hidden_dim": 8,
        "l2_reg": 1e-3,
        "dropout": 0.1,
        "lr": 1e-3,
        "epochs": 300,
        "batch_size": 16,
        "patience": 25,
    },
    "AE_TEMPORAL": {
        "encoding_dim": 6,
        "hidden_dim": 12,
        "l2_reg": 1e-4,
        "dropout": 0.1,
        "lr": 1e-3,
        "epochs": 150,
        "batch_size": 64,
        "patience": 15,
    },
}

FEATURES_ESPACIAIS = {
    "geral": [
        "qt_por_hab",
        "vl_por_hab",
        "ticket_medio",
        "prop_qt_pj",
        "razao_recebedor_pagador_vl",
        "cv_vl_mensal",
        "pib_per_capita",
        "densidade_demografica",
    ],
    "pf": [
        "qt_pf_por_hab",
        "vl_pf_por_hab",
        "ticket_medio_pf",
        "razao_recebedor_pagador_pf",
        "prop_pagador_pf",
        "cv_vl_pf_mensal",
        "pib_per_capita",
        "densidade_demografica",
    ],
}

COLS_LOG_ESPACIAL = {
    "geral": [
        "qt_por_hab",
        "vl_por_hab",
        "ticket_medio",
        "razao_recebedor_pagador_vl",
        "pib_per_capita",
        "densidade_demografica",
    ],
    "pf": [
        "qt_pf_por_hab",
        "vl_pf_por_hab",
        "ticket_medio_pf",
        "razao_recebedor_pagador_pf",
        "pib_per_capita",
        "densidade_demografica",
    ],
}

FEATURES_TEMPORAIS = {
    "geral": {
        "nivel": [
            "qt_por_hab",
            "vl_por_hab",
            "ticket_medio",
            "prop_qt_pj",
            "qt_por_hab_lag1",
            "vl_por_hab_lag1",
            "vl_por_hab_lag2",
            "mm3_vl_por_hab",
        ],
        "dinamica": [
            "var_mensal_qt",
            "var_mensal_vl",
            "desvio_mm3_vl",
            "mes_sin",
            "mes_cos",
        ],
    },
    "pf": {
        "nivel": [
            "qt_pf_por_hab",
            "vl_pf_por_hab",
            "ticket_medio_pf",
            "razao_recebedor_pagador_pf",
            "qt_pf_por_hab_lag1",
            "vl_pf_por_hab_lag1",
            "vl_pf_por_hab_lag2",
            "mm3_vl_pf_por_hab",
        ],
        "dinamica": [
            "var_mensal_qt_pf",
            "var_mensal_vl_pf",
            "desvio_mm3_vl_pf",
            "mes_sin",
            "mes_cos",
        ],
    },
}
