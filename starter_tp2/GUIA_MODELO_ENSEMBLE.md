# Guia Completo do Zero: Como Funciona o Modelo Campeão (`0,06648` no Kaggle)

Este guia foi escrito para que **qualquer pessoa — mesmo partindo do zero — entenda intuitivamente** como foi construído o modelo final de [starter.ipynb](starter.ipynb), por que cada decisão faz sentido e por que ele levou o placar público de **`0,11965` para `0,06648`** (`submission.csv`), reproduzindo o resultado de ponta a ponta com semente fixa (`RANDOM_STATE = 42`).

---

## 1. O problema em termos simples

Temos o histórico diário (`2010–2016`, `230.130` linhas) de quantas unidades (`num_sold`) foram vendidas em **90 combinações**:

$$6\text{ países} \times 3\text{ lojas} \times 5\text{ produtos} = 90\text{ séries temporais}$$

O desafio é prever **os próximos 3 anos (`2017–2019`, `98.550` linhas)** de uma só vez, sendo avaliado pelo **MAPE** (Erro Percentual Absoluto Médio):

$$\text{MAPE} = \frac{100\%}{N} \sum_{i=1}^{N} \frac{|\hat{y}_i - y_i|}{y_i}$$

### Por que esse problema é traiçoeiro se você só "jogar um modelo de ML"?
1. **Escalas absurdamente diferentes:** a Noruega vende em média `1.422,6` unidades/dia; o Quênia vende `20,4`. No MAPE, errar **10 unidades** no Quênia equivale a **50% de erro**; errar **10 unidades** na Noruega é **0,7%**.
2. **Prever 3 anos sem ver o futuro:** em séries curtas (`2010–2016`), árvores de decisão não extrapolam tendências acima do maior valor do treino, e modelos que projetam retas (`Prophet` linear) explodem quando um país muda de direção (ex.: Noruega caindo em 2014–2016).
3. **Valores faltantes não aleatórios (censura à esquerda):** `8.871` linhas (`3,85%` do treino) são `NaN` exclusivamente no **Canadá** (quando vendas ficariam abaixo de `200`) e no **Quênia** (abaixo de `5`), principalmente no `PRODUTO_A`.

---

## 2. A grande descoberta da EDA: as 4 engrenagens multiplicativas

Em vez de tratar as 90 séries como 90 problemas separados, nossa Análise Exploratória (Seção 1 de `starter.ipynb`) revelou que as vendas seguem uma **estrutura multiplicativa quase perfeita de 4 engrenagens**:

$$\text{Vendas}(d, c, l, p) \;\approx\; \underbrace{\text{Patamar do País}(c, \text{ano})}_{\text{PIB per capita + CPI}} \;\times\; \underbrace{\text{Calendário}(d, c)}_{\text{Dia da semana + Ano Novo + Onda pós-feriado}} \;\times\; \underbrace{\text{Fatia da Loja}(l)}_{\text{Constante universal}} \;\times\; \underbrace{\text{Fatia do Produto}(d, p)}_{\text{Sazonalidade anual + bienal}}$$

Veja o papel intuitivo de cada engrenagem:

1. **Fatia da Loja (engrenagem constante):** não importa o país, o produto ou o dia — as vendas sempre se dividem quase nas mesmas proporções entre as 3 lojas:
   * `LOJA_DESCONTO`: `18,43%`
   * `LOJA_ECONOMICA`: `37,39%`
   * `LOJA_PREMIUM`: `44,18%`
2. **Fatia do Produto (sazonalidade compartilhada + ciclo de 2 anos):** em um mesmo dia, o "mix" de produtos vendidos é praticamente idêntico em todos os países. Os produtos A, D e E têm ciclo anual (1 ano), enquanto **B e C têm ciclo bienal (2 anos / `730,5` dias)** — alternando picos entre anos pares e ímpares.
3. **Calendário e Onda Pós-Feriado (`[0, +9]` dias):**
   * Finais de semana vendem mais (pico no domingo).
   * Entre `23/dez` e `10/jan` há o pico de Ano Novo (chegando a `+30–40%`).
   * **Descoberta decisiva:** analisando **apenas 2010–2012** (sem tocar na validação), vimos que em **todos os 6 países** as vendas não sobem só no dia do feriado nacional — elas formam uma **onda em formato de sino que começa em `+1` dia, atinge o pico de `+5%` a `+8%` entre `+4` e `+5` dias depois do feriado, e volta ao normal no dia `+9`**.
4. **Patamar Anual do País (`PIB per capita` + `CPI`):**
   * Por que a Noruega caiu `-31%` entre 2013 e 2016 e voltou a subir em 2017? Pela economia em dólares!
   * Comparando com o **PIB per capita nominal em USD (`NY.GDP.PCAP.CD`)** do Banco Mundial, a correlação em escala logarítmica entre os 6 países de `2010–2016` é **$R^2 = 0{,}99949$** (uma linha reta quase exata do Quênia até a Noruega!).
   * Depois de dividir pelo PIB per capita, o pequeno desvio restante por país tem correlação **$r = +0{,}8493$** com o **Índice de Preços ao Consumidor (`FP.CPI.TOTL`, CPI)** — capturando a evolução nominal doméstica (especialmente forte no Quênia).

---

## 3. A escada completa de hipóteses (como saímos de `12,63%` para `4,69%` / `0,06648`)

Cada passo do notebook testa **uma hipótese clara** nos mesmos 4 cortes temporais (`2013`, `2014`, `2015`, `2016`), medindo o MAPE apenas sobre vendas reais observadas (nunca sobre valores imputados):

| Etapa / Hipótese | Ideia central (o que mudou?) | Local Geral (3a) | Local Ano 1 | Local Anos 2–3 | Kaggle Público (2017) |
| --- | --- | ---: | ---: | ---: | ---: |
| **1. Baseline ingênuo (`364d`)** | Copia a venda de 52 semanas atrás | `12,629%` | `8,226%` | `14,834%` | — |
| **2. Híbrido `Ridge congelado` + Boosting** | Tira reta de tendência e corrige resíduo com árvores (L1) | `11,498%` | `6,249%` | `14,127%` | `0,10685` |
| **3. Decomposição Ridge (`starter` anterior)** | Usa as 4 engrenagens com Páscoa global e nível ancorado em 2016 | `10,497%` | `6,106%` | `12,696%` | `0,11965` |
| **4. + Calendário `Prophet` e feriados `[0, +9]`** | Troca o calendário global pelos feriados nacionais de cada país | `10,342%` | `5,882%` | `12,576%` | `0,11763` |
| **5. + Ciclo Global `AR(1)` (sem PIB)** | Em vez de congelar 2016 (`-5,03%` fundo), faz a média global reverter com `AR(1)` | `9,240%` | `5,736%` | `10,996%` | `0,10723` |
| **6. + PIB per capita (`NY.GDP.PCAP.CD`)** | Normaliza o alvo para $z = \log(y / \text{PIB\_pc})$ e combina 5 arquiteturas | `4,750%` | `4,461%` | `4,895%` | `0,07650` |
| **7. + CPI (`FP.CPI.TOTL`) [FINAL]** | **Adiciona o CPI para corrigir o drift residual em cada país** | **`4,695%`** | **`4,553%`** | **`4,766%`** | **`0,06648`** |

### Duas hipóteses que testamos e descartamos (transparência científica)
* **`PIB permanente (80% t + 20% t-1) + CPI`:** parecia melhor no erro de 3 anos (`4,600%`), mas misturar 20% do ano anterior atrasou a reação na virada econômica de 2017 (`Ano 1`: `4,553% → 4,654%`; `2015→1a`: `4,452% → 4,807%`), piorando o placar público para **`0,08023`**.
* **`CPI compartilhado forçado` em Prophet, SARIMAX e HGBR:** baixou os Anos 2–3 (`4,766% → 4,708%`), mas piorou o Ano 1 local (`4,553% → 4,598%`) e também piorou no placar público frente a `0,06648` (essa submissão foi preservada em `submission_pib_cpi_polido.csv`).

---

## 4. Por que normalizar em $\log(y / \text{PIB\_pc})$ e usar um Ensemble de 5 Arquiteturas?

### O truque mais importante: $z = \log(\text{num\_sold} / \text{PIB\_pc})$
Em vez de passar o PIB apenas como uma coluna extra, nós **dividimos as vendas pelo PIB per capita do país em escala logarítmica antes de treinar**:
1. **Impede sobreajuste da inclinação do PIB:** em cortes com apenas 3 anos de treino (`2010–2012`), estimar uma inclinação livre $\hat\beta$ gera ruído amostral (`5,50%`). Assumir proporcionalidade direta ($\beta = 1$) é economicamente natural e muito mais estável.
2. **Salva as árvores de boosting e o Prophet:** como Quênia e Singapura crescem acima do máximo histórico do treino, árvores (`HGBR`) com PIB como *feature* travam no teto do treino (`8,14%` de erro). Prevendo $z = \log(y / \text{PIB\_pc})$, o alvo fica estacionário ao redor de uma constante por país e a árvore cai para **`4,901%`**!
3. **Igualdade no MAPE:** errar `0,05` em $\log$ significa errar aproximadamente `5%` em unidades, seja no Quênia (`20/dia`) ou na Noruega (`1.400/dia`).

### As 5 Arquiteturas do Comitê (todas livres de redes neurais)

```mermaid
flowchart LR
    IN["Treino 2010–2016 + Feriados (holidays) + Banco Mundial (PIB_pc & CPI)"] --> TARGET["Alvo em escala log normalizada por PIB_pc"]
    TARGET --> M1["1. Decomposição + FE-Ridge (4,853%)"]
    TARGET --> M2["2. Prophet flat + regressor CPI (4,895%)"]
    TARGET --> M3["3. Huber Linear Global (4,725%)"]
    TARGET --> M4["4. SARIMAX(1,0,0) + exog CPI (5,028%)"]
    TARGET --> M5["5. HistGradientBoosting L1 (4,901%)"]
    M1 --> ENS["Média Geométrica (peso 1/5 cada) -> 4,695% Geral | 0,06648 Kaggle"]
    M2 --> ENS
    M3 --> ENS
    M4 --> ENS
    M5 --> ENS
```

| Arquitetura | Como enxerga o problema | Ponto forte único (por que está no comitê) | MAPE Geral (3a) | MAPE `2015→1a` |
| --- | --- | --- | ---: | ---: |
| **1. Decomposição Multiplicativa + FE-Ridge** | Calcula volume pelo `PRODUTO_B`, aplica calendário compartilhado (`[0,+9]`) e estima um único $\hat\beta_{\text{CPI}}$ global em painel | **Menor variância estrutural** e **100% imune** a qualquer erro de imputação do `PRODUTO_A` | `4,853%` | `4,483%` |
| **2. `Prophet(growth='flat')` + regressor CPI** | Ajusta modelo Bayesiano aditivo **por país** em $\log(V/\text{PIB\_pc})$ sem tendência linear, com feriados `[0,+9]` e `add_regressor('log_cpi')` | Aprende a **amplitude própria de feriados e sazonalidade de cada país** com regularização Bayesiana | `4,895%` | `4,450%` |
| **3. `HuberRegressor` Global (90 séries)** | Regressão linear robusta (perda L1/L2) simultânea nas `230 mil` linhas com interações centradas `Produto × Fourier bienal` | O melhor modelo individual (`4,725%`); perda Huber reduz impacto de dias atípicos e evita ciclo bienal global espúrio | `4,725%` | `4,602%` |
| **4. `SARIMAX(1,0,0)` + exógeno CPI** | Série temporal mensal autorregressiva de ordem 1 sobre $\log(V/\text{PIB\_pc})$ com CPI exógeno | Captura a **memória de curto prazo** (autocorrelação entre meses seguidos) — **campeão individual em `2015→1a` (`4,368%`)** | `5,028%` | **`4,368%`** |
| **5. `HistGradientBoostingRegressor` (L1)** | Árvores de boosting nativas do scikit-learn treinadas com perda absoluta (`loss='absolute_error'`) | Única arquitetura **não-linear**: captura interações finas entre país, loja, produto, dia da semana e feriados | `4,901%` | `5,178%` |
| **Ensemble Final (Média Geométrica 1/5)** | $\hat y = \exp\!\left(\frac{1}{5}\sum_{m=1}^{5} \log \hat y_m\right)$ | Combina vieses complementares sem ajustar pesos empíricos na validação (evita *overfitting*) | **`4,695%`** | `4,452%` |

---

## 5. Exemplo numérico real passo a passo (`starter.ipynb`, Seção 9)

Veja como o modelo calcula literalmente na prática **3 dias reais de 2017** para `CANADA | LOJA_DESCONTO | PRODUTO_B` (`PIB_pc = $45.129,73`, `CPI = 111,98`, $\hat\beta_{\text{CPI}} = 0{,}1616$, `Vol_base_PIB_CPI = 10.670,66`):

| Data (2017) | O que há no calendário | `Vol_base` | `Cal` | `Loja` | `Mix` | 1. Decomp | 2. Prophet | 3. Huber | 4. SARIMAX | 5. HGBR L1 | **Ensemble Final** |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **2017-01-01 (Dom)** | Ano Novo + Domingo | `10.670,7` | **`1,4214`** | `0,1843` | `0,3473` | `970,90` | `946,13` | `971,68` | `988,42` | `943,85` | **`964,05`** |
| **2017-06-15 (Qui)** | Quinta-feira normal | `10.670,7` | **`0,9306`** | `0,1843` | `0,3522` | `644,72` | `651,96` | `651,32` | `654,34` | `665,13` | **`653,46`** |
| **2017-07-06 (Qui)** | **+5 dias após *Canada Day*** | `10.670,7` | **`0,9987`** | `0,1843` | `0,3524` | `692,21` | `686,58` | `699,60` | `702,27` | `706,43` | **`697,38`** |

Repare na beleza intuitiva da comparação entre `15/jun` e `06/jul`: **ambas são quintas-feiras**, no mesmo país, loja e produto, com apenas 3 semanas de diferença. O único salto (`653,46 → 697,38`, `+6,7%`) vem do fator de calendário `Cal` (`0,9306 → 0,9987`), que capturou exatamente o pico `+5` dias após o feriado nacional canadense!

---

## 6. Por que o local deu `4,55%` (Ano 1) e o placar público deu `6,65%` (`0,06648`)?

1. **Séries censuradas entram no placar oficial:** no treino, `CANADA | LOJA_DESCONTO | PRODUTO_A` e `QUENIA | LOJA_DESCONTO | PRODUTO_A` são 100% nulas, então ficam fora do cálculo local do MAPE. No teste de 2017, elas são avaliadas — e no Quênia (`~3–5` unidades/dia), errar apenas `1` unidade já representa `20–33%` de MAPE.
2. **Ruído macroeconômico residual de `~2,5%` ao ano:** mesmo com PIB e CPI, a razão `Vendas / PIB` ainda varia ligeiramente (`±2–3%`) de um ano para outro por fatores não capturados nas estatísticas anuais.
3. **Revisões do Banco Mundial:** os valores de `NY.GDP.PCAP.CD` publicados hoje contêm revisões posteriores à geração original do dataset.

---

## 7. Como reproduzir e arquivos preservados no repositório

* **Entrega principal (Moodle / Kaggle):** [starter.ipynb](starter.ipynb) + [submission.csv](submission.csv) (`98.550` previsões, reproduz `0,06648` com diferença máxima de `1e-8` rodando do zero com `RANDOM_STATE = 42` e dados do Banco Mundial embutidos offline).
* **Arquivos preservados como histórico dos experimentos:**
  * Notebooks: `experimentos_modelos.ipynb`, `experimento_autoencoder.ipynb`, `experimento_prophet.ipynb`, `experimento_melhorias.ipynb`, `modelo_final_ensemble.ipynb`.
  * Submissões preservadas: `submission_1.csv` (decomposição original), `submission_prophet.csv` (`0,11763`), `submission_sem_externos.csv` (`0,10723`), `submission_pib_ensemble.csv` (`0,07650`), `submission_pib_perm_cpi.csv` (`0,08023`), `submission_pib_cpi.csv` (`0,06648`), `submission_pib_cpi_polido.csv`.
  * Dados externos salvos localmente para auditoria: `data/world_bank_macro.csv`, `data/world_bank_gdp_pcap.csv`, `data/world_bank_gdp_2009_2019.csv`.
