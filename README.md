# Aprendizado de Máquina A (Competição)
![Badge Concluído](https://img.shields.io/badge/Status-Conclu%C3%ADdo-green)
[![Data Science](https://img.shields.io/badge/UFMG-Ci%C3%AAncia%20de%20Dados-red)](https://dcc.ufmg.br/)

# Previsão de Inadimplência de Empréstimo 📊

Este repositório contém a solução desenvolvida para a competição interna de **Previsão de Inadimplência de Empréstimo** da disciplina **ICE181 — Aprendizado de Máquina A** (Universidade Federal de Minas Gerais - UFMG).

O objetivo do desafio foi construir um modelo capaz de prever o risco de inadimplência (`loan_status`) em contratos de crédito, utilizando **estritamente algoritmos lineares e discriminantes**, conforme as restrições da disciplina.

---

## 🚀 Desempenho e Resultados

O modelo final (**Modelo 9**) consiste em uma **Regressão Logística L1 (Lasso, $C=0.1$)** com *Target Encoding* por *cross-fitting* interno e limiares cumulativos, obtendo os seguintes resultados:

* **PR AUC (CV 5-Fold Local):** `0.88937 ± 0.00952`
* **ROC AUC (CV 5-Fold Local):** `0.96347 ± 0.00328`
* **Leaderboard Público (Kaggle):** `0.98086`

---

## 📁 Estrutura do Repositório

```text
.
├── starter/
│   ├── data/
│   │   ├── train.csv              # Base de treino com rótulo loan_status
│   │   └── test.csv               # Base de teste da competição
│   ├── anomalias_historico.png    # Gráficos da análise exploratória (EDA)
│   ├── starter.ipynb              # Notebook principal (reprodutibilidade ponta a ponta)
│   ├── submission.csv             # Submissão final enviada ao Kaggle
│   └── submission_inverted.csv    # Submissão alternativa/controle
├── LICENSE                        # Licença do repositório
└── README.md                      # Documentação do projeto

```

---

## 🛠️ Metodologia & Engenharia de Atributos

A solução explorou ao máximo a representação espacial dos dados para permitir que a Regressão Logística capturasse fronteiras de decisão complexas e não-lineares:

1. **Limpeza Defensiva:**
* Inconsistências físicas e cadastrais (ex.: idade fora de $[18, 100]$, tempo de emprego $> \text{idade} - 14$, histórico de crédito $> \text{idade} - 18$) foram convertidas em `NaN` e imputadas pela mediana dentro de cada *fold*.


2. **Transformações Financeiras:**
* Aplicação de $\log(1 + x)$ nas variáveis de renda anual e valor do empréstimo para suavizar a cauda longa.
* Cálculo da razão exata valor/renda (`proporcao_calculada`) e estimativa do comprometimento de renda ($DTI$).


3. **Discretização por Limiares Cumulativos (`QuantisCumulativos`):**
* Substituição das faixas discretas por indicadores ordinais cumulativos ($x \ge c_k$), permitindo que a Regressão Logística atue como um modelo linear por partes (*piecewise linear*).


4. **Combinações Categóricas de Perfil:**
* Criação de atributos cruzados (`moradia_grau`, `finalidade_grau` e `moradia_finalidade`) para capturar efeitos de risco específicos por perfil de cliente.


5. **Codificação Supervisionada de Renda (*Target Encoding*):**
* Mapeamento do risco por faixa de renda anual com suavização bayesiana ($m=5$).
* Utilização de *cross-fitting* interno (5 sub-folds no treino) para impedir vazamento de dados (*data leakage*).


6. **Seleção e Regularização L1:**
* Aplicação da penalidade Lasso ($C=0.1$, *solver* `liblinear`) para zerar automaticamente coeficientes redundantes da expansão polinomial de $2^{\text{a}}$ ordem.



---

## 📊 Evolução dos Modelos (Validação Cruzada vs. Leaderboard)

| # | Modelo / Abordagem | PR AUC Local (CV 5-Fold) | ROC AUC Local | Leaderboard Público |
| --- | --- | --- | --- | --- |
| **1** | Baseline: Regressão Logística Simples | $0,65088 \pm 0,00631$ | $0,88645 \pm 0,00390$ | 0.76047 |
| **2** | LDA com Engenharia de Atributos | $0,67898 \pm 0,00921$ | $0,89959 \pm 0,00477$ | 0.78052 |
| **3** | Regressão Logística Linear + FeatEng ($C=1.0$) | $0,71487 \pm 0,00856$ | $0,90647 \pm 0,00428$ | — |
| **4** | Regressão Logística Polinomial ($C=10.0$) | $0,71502 \pm 0,00877$ | $0,90641 \pm 0,00431$ | — |
| **5** | Logística com Faixas e Interações ($C=0.01$) | $0,84152 \pm 0,01214$ | $0,93532 \pm 0,00656$ | 0.92234 |
| **6** | Logística com Rendas Recorrentes e Perfis | $0,87289 \pm 0,01139$ | $0,95505 \pm 0,00474$ | 0.96529 |
| **7** | Logística com Regularização por Bloco e Intervalos | $0,87757 \pm 0,01051$ | $0,95854 \pm 0,00395$ | 0.97001 |
| **8** | Logística L1 com Limiares e Taxa por Renda ($m=20$) | $0,88857 \pm 0,00938$ | $0,96331 \pm 0,00319$ | 0.98021 |
| **9** | **Logística L1 com Suavização Reduzida ($m=5$) (Campeão)** | **$0,88937 \pm 0,00952$** | **$0,96347 \pm 0,00328$** | **0.98086** |

---

## 💻 Ambiente & Dependências

O projeto foi executado no seguinte ambiente:

* **Python:** 3.12+
* **NumPy:** 2.5.4
* **pandas:** 3.1.0
* **scikit-learn:** 1.9.1
* **SciPy:** 1.18.1
* **Matplotlib:** 3.10.9
* **seaborn:** 0.13.2

### Como Reproduzir os Resultados

1. Clone o repositório:
```bash
git clone [https://github.com/Doctor-Math/nome-do-repositorio.git](https://github.com/Doctor-Math/nome-do-repositorio.git)
cd nome-do-repositorio

```


2. Certifique-se de que os arquivos `train.csv` e `test.csv` estão localizados na pasta `starter/data/`.
3. Execute o notebook `starter/starter.ipynb` de ponta a ponta. O código utilizará a semente fixa (`RANDOM_STATE = 42`) e gerará exatamente o arquivo `submission.csv` enviado ao Kaggle.

---

## 👥 Autores

* **Felipe Silva Fraga Damasceno** — Matrícula: 2024023708 (`felipedamasceno-14@ufmg.br`)
* **Matheus Soares dos Santos de Freitas** — Matrícula: 2024080043 (`matheussdsf@ufmg.br`)

---

## 📜 Licença

Este projeto está sob a licença [MIT](https://www.google.com/search?q=LICENSE).


```
