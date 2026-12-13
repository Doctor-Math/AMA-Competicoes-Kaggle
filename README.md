# ICE181 — Aprendizado de Máquina A (Competições Kaggle) 🎓

![Badge Concluído](https://img.shields.io/badge/Status-Conclu%C3%ADdo-brightgreen)
[![Data Science](https://img.shields.io/badge/UFMG-Ci%C3%AAncia%20de%20Dados-red)](https://dcc.ufmg.br/)
![Python](https://img.shields.io/badge/Python-3.12%2B-blue)

Repositório dedicado às soluções desenvolvidas para as competições internas da disciplina **ICE181 — Aprendizado de Máquina A** do Bacharelado em Ciência de Dados da **Universidade Federal de Minas Gerais (UFMG)**.

---

## 📌 Visão Geral das Competições

| Trabalho | Problema | Restrições / Regras | Métrica | Status |
| :--- | :--- | :--- | :---: | :---: |
| **Trabalho 1** | Previsão de Inadimplência de Empréstimo (`loan_status`) | Estritamente modelos lineares e discriminantes | PR AUC | ✅ Concluído (`0.98086` Público) |
| **Trabalho 2** | Previsão de Vendas Diárias no Varejo (`num_sold`) | Séries temporais (2017–2019); proibido redes neurais | MAPE | ✅ Concluído (`0.04301` Público / `4,301%`) |

---

## 📈 Trabalho 2: Previsão de Vendas Diárias (Séries Temporais)
![Badge Concluído](https://img.shields.io/badge/Status-Conclu%C3%ADdo-brightgreen)

Previsão diária de demanda (`num_sold`) para **90 séries temporais** ($6 \text{ países} \times 3 \text{ lojas} \times 5 \text{ produtos}$) ao longo de 3 anos futuros (`2017–2019`) a partir do histórico de `2010–2016` (230.130 registros), avaliada por **MAPE** (Placar Público em `2017` e Privado em `2018–2019`).

### 🛠️ Metodologia & Diagnóstico Exploratório
- **Imputação Multiplicativa de Censura à Esquerda:** Os `8.871` valores ausentes (MNAR) ocorrem exclusivamente no Canadá (mínimo observado `200`, teto `199`) e no Quênia (mínimo observado `5`, teto `4,9`), concentrados no `PRODUTO_A`. As ausências são reconstruídas pela razão diária nos países completos ancorada no `PRODUTO_B`.
- **Decomposição Log-Linear e Invariância de Fatores:** A participação das lojas (`~18,4%`, `~37,4%`, `~44,2%`) e o mix de produtos (com sazonalidade bienal em `PRODUTO_B` e `PRODUTO_C`) repetem-se de forma estável entre países e lojas, permitindo fatorar as vendas e trabalhar em escala logarítmica para alinhar a otimização ao erro percentual relativo (MAPE).
- **Calendário Oficial e Onda Pós-Feriado:** Uso de feriados nacionais via `holidays` (`observed=False`, removendo domingos genéricos e isolando `23/dez` a `10/jan`), modelando o efeito pós-feriado na janela `[0, +9]` dias, além da decomposição do nível em ciclo global e posição relativa do país.
- **Variáveis Macroeconômicas Públicas (*World Bank Open Data*, 2010–2019):** Incorporação de PIB per capita nominal em USD (`NY.GDP.PCAP.CD`) e Índice de Preços ao Consumidor — CPI (`FP.CPI.TOTL`, `2010 = 100`), com normalização do alvo em $\ln(y / \text{PIB\ pc})$ e ajuste de CPI.
- **Validação Temporal Estrita:** Protocolo *out-of-time* em 4 cortes (`2013-01-01`, `2014-01-01`, `2015-01-01` e `2016-01-01`), congelando o modelo a cada corte e avaliando **Ano 1**, **Anos 2–3** e **Geral** exclusivamente sobre vendas observadas.

### 📊 Evolução dos Modelos (Validação Temporal vs. Leaderboard)

| # | Modelo / Abordagem | MAPE Ano 1 | MAPE Anos 2–3 | MAPE Geral (Val.) | Leaderboard Público |
| :---: | :--- | :---: | :---: | :---: | :---: |
| **1** | Baseline: *Seasonal Naive* (Lag 364 dias) | 8,226% | 14,834% | 12,629% | — |
| **2** | Decomposição Multiplicativa (`starter.ipynb`) | 6,106% | 12,696% | 10,497% | — |
| **3** | Decomposição Prophet (`growth='flat'`, feriados `[0, +9]`) | 5,882% | 12,576% | 10,342% | — |
| **4** | Sem PIB · *Global AR(1) + Cal Compartilhado* | 5,736% | 10,996% | 9,240% | — |
| **5** | **Ensemble de 5 Arquiteturas V1 ($\ln(y/\text{PIB\_pc})$)** | **4,461%** | **4,895%** | **4,750%** | — |
| **6** | **Ensemble de 5 Arquiteturas V2 ($\ln(y/\text{PIB\_pc}) + \text{CPI}$)** | **4,598%** | **4,708%** | **4,671%** (4,358%*) | **4,671%** (V2) |
| **7** | **Ensemble de 5 Arquiteturas V3 (Final)** | — | — | **4,184%** | **4,301%** (`0,04301`) |

*\*A V2 original de `0,06648` registrou `4,707%` de MAPE geral na validação de 4 cortes, caindo para `4,671%` com a normalização compartilhada do CPI e `4,358%` no protocolo de três anos; a V3 alcançou `4,184%` de MAPE local e `4,301%` no placar público (placar privado ainda não divulgado).*

- **Arquiteturas do Ensemble Final:** Decomposição Multiplicativa, Prophet (`growth='flat'`), `HuberRegressor` Global, `SARIMAX(1,0,0)` e `HistGradientBoostingRegressor` com perda L1 (`absolute_error`) — sem redes neurais.
- **Limitações Principais:** O uso de séries anuais realizadas de PIB per capita e CPI em `2017–2019` constitui avaliação macroeconômica *ex-post* (em produção real seriam necessárias projeções macroeconômicas), o MAPE exclui os dias censurados (MNAR) do `PRODUTO_A` no Canadá e no Quênia, e a média geométrica de pesos iguais ($1/5$) não otimiza pesos específicos por país ou horizonte.

---

## 💳 Trabalho 1: Previsão de Inadimplência de Empréstimo
![Badge Concluído](https://img.shields.io/badge/Status-Conclu%C3%ADdo-brightgreen)

Classificação de risco de crédito (`loan_status`) sob a restrição de utilizar **estritamente algoritmos lineares e discriminantes**.

### 🛠️ Metodologia Resumida
- **Limpeza & Transformações:** Tratamento defensivo de inconsistências cadastrais, transformação $\log(1+x)$ em variáveis assimétricas, cálculo de razão empréstimo/renda e comprometimento ($DTI$).
- **Representação Não Linear:** Discretização ordinal por limiares cumulativos (`QuantisCumulativos`), cruzamentos categóricos (`moradia_grau`, `finalidade_grau`, `moradia_finalidade`) e *Target Encoding* bayesiano ($m=5$) com *cross-fitting* interno de 5 folds.
- **Modelo Campeão:** Regressão Logística com regularização L1 (Lasso, $C=0.1$, *solver* `liblinear`) sobre expansão polinomial de 2ª ordem.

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
├── starter/                  # Solução da 1ª competição (Classificação Linear)
│   ├── starter.ipynb
│   └── submission.csv
├── starter_tp2/              # Solução da 2ª competição (Séries Temporais)
│   ├── data/                 # train.csv, test.csv e séries externas do Banco Mundial
│   ├── eda_diagnostico.jpg   # Diagnóstico exploratório
│   ├── diagnostico_modelo_final.png # Diagnóstico do modelo final
│   ├── modelo_final_ensemble.ipynb # Pipeline final reprodutível (Ensemble 5 arquiteturas)
│   ├── experimento_prophet.ipynb
│   ├── experimento_melhorias.ipynb
│   ├── experimento_autoencoder.ipynb
│   ├── relatorio_tp2.tex     # Relatório em LaTeX (4–6 páginas)
│   └── submission.csv        # Submissão final do Kaggle
├── LICENSE
└── README.md
```

## 👥 Contribuintes

O desenvolvimento técnico e a redação dos relatórios analíticos foram conduzidos equitativamente pelo comitê de engenharia:

* [Felipe Silva Fraga Damasceno](https://github.com/felapas)
* [Matheus Soares dos Santos de Freitas](https://github.com/Doctor-Math) 

## 📜 Licença

Este projeto está sob a licença [MIT](https://www.google.com/search?q=LICENSE).
