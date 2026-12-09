# Metodologia e Glossário — Detecção de Anomalias no Pix (RN)

## 1. Premissa Fundamental: Anomalia Estatística $\neq$ Fraude
Os dados públicos do Banco Central são **agregados por município e mês** e não possuem rótulos de fraude (*ground truth*). Portanto, aplicamos **Aprendizado Não Supervisionado** para detectar **anomalias estatísticas** — municípios ou meses cujo comportamento diverge do padrão esperado. Essas anomalias refletem fenômenos econômicos reais (polos turísticos, parques eólicos, concentração industrial, 13º salário ou baixa bancarização), e não fraudes bancárias individuais.

## 2. Fontes de Dados Oficiais
* **Banco Central do Brasil (BCB — Dados Abertos / API Olinda):** Série mensal de transações Pix por município (`VL_PagadorPF`, `QT_PagadorPF`, `VL_RecebedorPF`, `QT_RecebedorPF` e equivalentes PJ), filtrada para os 167 municípios do Rio Grande do Norte (UF 24). O mês mais recente incompleto é removido para evitar falsos outliers temporais.
* **IBGE (APIs de Localidades e SIDRA):** População residente e densidade demográfica (Censo 2022 — Tabelas 4709 e 4714) e PIB municipal (Tabela 5938). Utilizados para normalização *per capita* e contextualização estrutural.

## 3. Dois Recortes e Dois Cenários
* **Recorte Geral (PF + PJ) vs. Pessoa Física (PF):** Transações PJ concentram grandes valores em poucos polos empresariais e energéticos. Isolar PF limpa essa distorção e evidencia o comportamento financeiro da população local.
* **Cenário 1 — Espacial (167 municípios):** Modela o perfil médio dos últimos 12 meses de cada município para identificar localidades que destoam do padrão estadual.
* **Cenário 2 — Temporal (Séries Mensais):** Modela o histórico mês a mês com divisão estritamente cronológica (75% treino/validação histórica, 25% teste *out-of-sample*) e padronização intra-municipal ajustada apenas no treino (evitando *data leakage*).

## 4. Como funciona o Autoencoder e o MSE
Um **Autoencoder** é uma rede neural que comprime as variáveis de entrada em um espaço latente reduzido (*bottleneck*) e tenta reconstruí-las na saída.
* Padrões comuns são reconstruídos com erro baixo.
* Padrões atípicos geram alto **Erro Quadrático Médio de Reconstrução (MSE)**.
* **Explicabilidade:** Decompondo o erro quadrático por atributo, identificamos qual variável (`principal_variavel_erro`) mais contribuiu para o município ser classificado como anomalia.

## 5. Limiares de Sensibilidade ($P_{95}$, $P_{97,5}$ e $P_{99}$)
Como não há rótulos, o ponto de corte é definido por percentis da distribuição do MSE:
* **$P_{95}$ (Top 5%):** Limiar principal; captura anomalias moderadas e fortes (~9 municípios no RN).
* **$P_{97,5}$ (Top 2,5%):** Limiar intermediário (~5 municípios).
* **$P_{99}$ (Top 1%):** Limiar restrito; isola apenas os casos mais extremos (~2 municípios).

## 6. Validação por Consenso (AE vs. Isolation Forest vs. LOF)
Para validar os resultados sem rótulos, confrontamos o Autoencoder com duas famílias distintas de algoritmos:
* **Isolation Forest (IF):** Baseado em árvores de isolamento aleatórias.
* **Local Outlier Factor (LOF):** Baseado em densidade local de vizinhos.
Observações sinalizadas por **2 ou 3 algoritmos** (`consenso_votos >= 2`) possuem alta robustez estatística.

## 7. Glossário das Variáveis de Erro
| Variável | Significado | O que indica quando gera erro alto |
| :--- | :--- | :--- |
| `vl_por_hab` / `vl_pf_por_hab` | Volume financeiro mensal via Pix dividido pela população. | Movimentação financeira *per capita* muito acima (turismo/empresas) ou abaixo da mediana estadual. |
| `qt_por_hab` / `qt_pf_por_hab` | Quantidade mensal de transações Pix por habitante. | Frequência de uso muito intensa ou baixa bancarização digital. |
| `ticket_medio` / `ticket_medio_pf` | Valor médio por transação (`vl / qt`). | Transações unitárias atipicamente altas (ex.: negócios/serviços caros) ou muito baixas. |
| `prop_qt_pj` | Proporção de transações envolvendo Pessoa Jurídica. | Forte concentração comercial, industrial ou de parques energéticos no município. |
| `prop_pagador_pf` | Proporção de transações PF iniciadas pelo morador como pagador. | Assimetria entre o perfil de consumo (pagador) e recebimento (recebedor). |
| `razao_recebedor_pagador_vl` / `_pf` | Razão entre valor recebido e valor pago no município. | Fluxo líquido atípico de entrada (turismo/remessas) ou saída de recursos. |
| `cv_vl_mensal` / `cv_vl_pf_mensal` | Coeficiente de variação mensal do volume nos últimos 12 meses. | Forte sazonalidade ou choques pontuais de volume ao longo do ano. |
| `pib_per_capita` | PIB municipal dividido pela população (IBGE). | Anomalia estrutural/econômica: riqueza municipal muito distante da média estadual. |
| `densidade_demografica` | Habitantes por km² (IBGE). | Anomalia demográfica: cidades altamente urbanizadas (ex.: Natal, Parnamirim) frente ao interior. |