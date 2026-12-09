# Detecção de Anomalias no Pix (RN) utilizando Autoencoders

Projeto de disciplina de mestrado aplicando **Autoencoders** (aprendizado profundo não supervisionado) para detecção de anomalias espaciais e temporais nas transações Pix dos **167 municípios do Rio Grande do Norte**, com comparação frente a **Isolation Forest** e **Local Outlier Factor (LOF)** e painel web interativo.

---

## Pré-requisitos

* **Python:** versão `3.10`, `3.11` ou `3.12` (requisito do TensorFlow).
* **uv:** gerenciador de pacotes e ambientes Python.
  * **macOS / Linux:**
    ```bash
    curl -LsSf https://astral.sh/uv/install.sh | sh
    ```
  * **Windows (PowerShell):**
    ```powershell
    powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
    ```

---

## Instalação e Configuração

1. **Clone ou baixe o repositório** e entre na pasta do projeto:
   ```bash
   git clone <URL_DO_SEU_REPOSITORIO>
   cd pix-rn-autoencoders
   ```

2. **Adicione a base de dados do Banco Central:**
   * Coloque o arquivo `historico_pix_rn.csv` (separador `;`) dentro da pasta `data/raw/`.
   * Os dados demográficos e econômicos do IBGE (Censo 2022 e PIB Municipal) são coletados automaticamente via API oficial na primeira execução e salvos em cache em `data/processed/ibge_rn.csv`.

3. **Crie o ambiente virtual e instale as dependências:**
   ```bash
   uv sync
   ```
   *(Caso seu Python global seja 3.13+, force o 3.12 com `uv python install 3.12 && uv sync --python 3.12`.)*

---

## Como Executar

### 1. Rodar os testes unitários e cobertura
```bash
uv run pytest -v --cov=src/pix_rn --cov=app --cov-report=term-missing
```

### 2. Executar a análise e treinar os modelos (Notebook)
* Abra `notebooks/analise_pix_rn.ipynb` no VS Code.
* Selecione o kernel do ambiente `.venv` criado pelo `uv`.
* Execute todas as células (*Run All*). Isso treinará os Autoencoders nos recortes **Geral (PF+PJ)** e **Pessoa Física (PF)** e salvará os resultados em `data/processed/`.

### 3. Iniciar o Painel Interativo (FastAPI + Mapa do RN)
```bash
uv run uvicorn app.main:app --reload
```
Acesse **`[http://127.0.0.1:8000](http://127.0.0.1:8000)`** no navegador.

---

## Estrutura do Projeto

```text
pix-rn-autoencoders/
├── data/
│   ├── raw/                  # historico_pix_rn.csv (BCB)
│   └── processed/            # Cache IBGE e CSVs gerados pelo notebook
├── docs/
│   └── METODOLOGIA.md        # Documentação metodológica e glossário
├── src/
│   └── pix_rn/               # Pipeline modular (coleta, features, modelos, métricas)
├── notebooks/
│   └── analise_pix_rn.ipynb  # Notebook unificado (EDA, treino e comparação)
├── tests/                    # Testes unitários (pytest)
└── app/                      # Backend FastAPI + Frontend interativo (SVG)
```

Para detalhes sobre o funcionamento dos modelos, limiares e dicionário de variáveis, consulte [`docs/METODOLOGIA.md`](docs/METODOLOGIA.md).