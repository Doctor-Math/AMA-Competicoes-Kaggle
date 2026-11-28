# ICE181 — Aprendizado de Máquina A (Competições Kaggle) 🎓

![Badge Em Andamento](https://img.shields.io/badge/Status-Em%20andamento-yellow)
[![Data Science](https://img.shields.io/badge/UFMG-Ci%C3%AAncia%20de%20Dados-red)](https://dcc.ufmg.br/)
![Python](https://img.shields.io/badge/Python-3.12%2B-blue)

Repositório dedicado às soluções desenvolvidas para as competições internas da disciplina **ICE181 — Aprendizado de Máquina A** do Bacharelado em Ciência de Dados da **Universidade Federal de Minas Gerais (UFMG)**.

---

## 📌 Visão Geral das Competições

| Trabalho | Problema | Restrições / Regras | Métrica | Status |
| :--- | :--- | :--- | :---: | :---: |
| **Trabalho 1** | Previsão de Inadimplência de Empréstimo (`loan_status`) | Estritamente modelos lineares e discriminantes | PR AUC | ✅ Concluído (`0.98086` Público) |
| **Trabalho 2** | Previsão de Vendas Diárias no Varejo (`num_sold`) | Séries temporais (2017–2019); proibido redes neurais | MAPE | 🔄 Em andamento |

---

## 📈 Trabalho 2: Previsão de Vendas Diárias (Séries Temporais)
![Badge Em Andamento](https://img.shields.io/badge/Status-Em%20andamento-yellow)

Previsão diária de demanda (`num_sold`) para **90 séries temporais** ($6 \text{ países} \times 3 \text{ lojas} \times 5 \text{ produtos}$) ao longo de 3 anos futuros (`2017–2019`) a partir do histórico de `2010–2016` (230.130 registros), avaliada por **MAPE** (Placar Público em `2017` e Privado em `2018–2019`).

### 🛠️ Metodologia & Diagnóstico Exploratório
* **Imputação Multiplicativa de Censura à Esquerda:** Os `8.871` valores ausentes ocorrem exclusivamente no Canadá ($y < 200$) e no Quênia ($y < 5$). Como o mix diário de produtos é invariante entre países e lojas, os valores censurados são reconstruídos via proporção diária dos países completos ancorada no `PRODUTO_B`.
* **Decomposição Log-Linear:** As séries seguem estrutura multiplicativa ( $\text{País}(t) \times \text{Loja} \times \text{Produto}(t) \times \text{Calendário}(t)$ ). A modelagem em $\ln(\text{num sold})$ lineariza os fatores e alinha a função de perda ao erro relativo (MAPE).
* **Engenharia Temporal & Calendário:** Tendência contínua por país, harmônicos de Fourier para sazonalidade anual (365,25 dias) e bienal (730,5 dias para o `PRODUTO_C`), indicadores de fim de semana e janela específica para o pico de Ano Novo (23/dez a 05/jan).
* **Validação Temporal:** Janela expansível (*Rolling-Origin*) de 1 ano (`2014`, `2015`, `2016`) espelhando o placar público e validação multi-horizonte de 3 anos (`Treino 2010–2013` $\rightarrow$ `Val 2014–2016`) espelhando o placar privado.

### 📊 Evolução dos Modelos (Validação Temporal vs. Leaderboard)

| # | Modelo / Abordagem | MAPE Val 2014 | MAPE Val 2016 | MAPE Média Rolling | Leaderboard Público |
| :---: | :--- | :---: | :---: | :---: | :---: |
| **1** | Baseline: *Seasonal Naive* (Lag 364 dias) | 8,36% | 8,26% | 10,19% | — |
| **2** | Regressão Ridge ($\ln y$ + Fourier + Interações) | 6,39% | 7,86% | 11,06% | — |
| **3** | HistGradientBoosting ($\ln y$) | 6,24% | **6,36%** | **9,53%** | — |
| **4** | Híbrido (Tendência Ridge + Resíduos HGBR) | **5,98%** | 6,70% | 9,83% | — |

Esses são os experimentos iniciais. No protocolo posterior de três anos, a V2 obteve **4,358% de MAPE local** e **4,671% no placar público**. A V3 obteve **4,184% de MAPE local** e **4,301% no placar público** (`0,04301`). [Guia de estudo](starter_tp2/GUIA_MODELO_ENSEMBLE.md) · [Notebook](starter_tp2/starter.ipynb) · [CSV V3](starter_tp2/submission.csv)

---

## 💳 Trabalho 1: Previsão de Inadimplência de Empréstimo
![Badge Concluído](https://img.shields.io/badge/Status-Conclu%C3%ADdo-brightgreen)

Classificação de risco de crédito (`loan_status`) sob a restrição de utilizar **estritamente algoritmos lineares e discriminantes**.

### 🛠️ Metodologia Resumida
* **Limpeza & Transformações:** Tratamento defensivo de inconsistências cadastrais, transformação $\log(1+x)$ em variáveis assimétricas, cálculo de razão empréstimo/renda e comprometimento ($DTI$).
* **Representação Não Linear:** Discretização ordinal por limiares cumulativos (`QuantisCumulativos`), cruzamentos categóricos (`moradia_grau`, `finalidade_grau`, `moradia_finalidade`) e *Target Encoding* bayesiano ($m=5$) com *cross-fitting* interno de 5 folds.
* **Modelo Campeão:** Regressão Logística com regularização L1 (Lasso, $C=0.1$, *solver* `liblinear`) sobre expansão polinomial de 2ª ordem.

### 📊 Resumo dos Modelos (CV 5-Fold vs. Leaderboard)

| # | Modelo / Abordagem | PR AUC (CV 5-Fold) | ROC AUC (CV 5-Fold) | Leaderboard Público |
| :---: | :--- | :---: | :---: | :---: |
| **1** | Baseline: Regressão Logística Simples | $0,65088 \pm 0,00631$ | $0,88645 \pm 0,00390$ | 0.76047 |
| **2** | LDA com Engenharia de Atributos | $0,67898 \pm 0,00921$ | $0,89959 \pm 0,00477$ | 0.78052 |
| **5** | Logística com Faixas e Interações ($C=0.01$) | $0,84152 \pm 0,01214$ | $0,93532 \pm 0,00656$ | 0.92234 |
| **7** | Logística com Regularização por Bloco | $0,87757 \pm 0,01051$ | $0,95854 \pm 0,00395$ | 0.97001 |
| **9** | **Logística L1 + Limiares + Target Encoding ($m=5$)** | **$0,88937 \pm 0,00952$** | **$0,96347 \pm 0,00328$** | **0.98086** |

---

## 📁 Estrutura do Repositório

```text
.
├── starter/      # Solução da 1ª competição (Classificação Linear)
│   ├── starter.ipynb
│   └── submission.csv
├── starter_tp2/      # Solução da 2ª competição (Séries Temporais)
│   ├── data/                      # train.csv e test.csv
│   ├── eda_diagnostico.png        # Diagnóstico exploratório
│   ├── starter.ipynb              # Pipeline reprodutível ponta a ponta
│   └── submission.csv             # Submissão final do Kaggle
├── LICENSE
└── README.md

```

## 📜 Licença

Este projeto está sob a licença [MIT](https://www.google.com/search?q=LICENSE).
