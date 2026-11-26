# Guia Completo do Zero: Do `0,11965` ao **Ensemble V2 (`0,04671` no Kaggle / `4,358%` local)**

Este guia explica **de forma intuitiva e defensável — partindo do zero —** toda a arquitetura de [starter.ipynb](starter.ipynb), por que a versão V1 obteve `0,06648` no Kaggle (`4,695%` local) e como **cinco melhorias estruturais transparentes** derrubaram o erro na validação temporal para **`4,358%` Geral** e **`4,180%` no Ano 1** — levando o placar público no Kaggle para **`0,04671`** (praticamente no piso teórico de ruído diário de `~4,13%`), gerando a submissão atual em [submission.csv](submission.csv) (preservada também em `submission_v2_ensemble.csv`).

---

## 1. O problema em termos simples

Temos o histórico diário (`2010–2016`, `230.130` linhas) de unidades vendidas (`num_sold`) em **90 séries temporais**:

$$6\text{ países} \times 3\text{ lojas} \times 5\text{ produtos} = 90\text{ séries}$$

O objetivo é prever **os 3 anos futuros (`2017–2019`, `98.550` linhas)** de uma só vez, avaliado pelo **MAPE**:

$$\text{MAPE} = \frac{100\%}{N} \sum_{i=1}^{N} \frac{|\hat{y}_i - y_i|}{y_i}$$

### Os 3 desafios centrais do problema
1. **Escalas discrepantes:** a Noruega vende em média `1.422,6` unidades/dia; o Quênia vende `20,4`. Errar `10` unidades no Quênia custa `~50%` de MAPE; errar `10` unidades na Noruega custa `0,7%`.
2. **Prever 3 anos à frente sem modelos neurais:** árvores padrão não extrapolam tendências econômicas fora do intervalo do treino, enquanto retas lineares (`Prophet linear`) explodem quando um país muda de direção (Noruega caiu `-31%` em dólar entre 2013 e 2016 e voltou a subir em 2017).
3. **Valores ausentes por censura à esquerda (MNAR):** `8.871` linhas (`3,85%` do treino) são `NaN` exclusivamente no **Canadá** (`num_sold < 200`) e no **Quênia** (`num_sold < 5`), sobretudo no `PRODUTO_A`.

---

## 2. As 4 engrenagens multiplicativas descobertas na EDA

A análise exploratória mostra que os dados seguem uma estrutura multiplicativa quase exata de **4 fatores independentes**:

$$\text{Vendas}(d, c, l, p) \;\approx\; \underbrace{\text{Patamar do País}(c, d)}_{\text{PIB nominal + PIB real + CPI rel + AR(1)}} \;\times\; \underbrace{\text{Calendário}(d, c)}_{\text{Dia da semana + EOY por país + Onda [0,+9]}} \;\times\; \underbrace{\text{Fatia da Loja}(l)}_{\text{Constante universal}} \;\times\; \underbrace{\text{Mix do Produto}(d, p)}_{\text{Fatoração } S_{ADE}}$$

1. **Fatia da Loja (invariância universal):** nos países completos (e em todos os 6 após a correção `+0,5`), a divisão entre lojas é praticamente constante ao longo dos 7 anos: `LOJA_DESCONTO ≈ 18,48%`, `LOJA_ECONOMICA ≈ 37,37%`, `LOJA_PREMIUM ≈ 44,15%`.
2. **Mix de Produtos:** `PRODUTO_A`, `D` e `E` possuem sazonalidade **anual (`365,25` dias)**, enquanto `PRODUTO_B` (`5,45%` de amplitude) e `PRODUTO_C` (`6,98%`) possuem forte ciclo **bienal (`730,5` dias)**.
3. **Calendário e Onda Pós-Feriado `[0, +9]` dias:** fins de semana crescem com pico no domingo, há pico de fim de ano (`23/dez–10/jan`), e os feriados nacionais geram uma **onda pós-feriado em sino** que começa no próprio dia (`+0d`), atinge `+6%` a `+8%` entre `+4` e `+5` dias depois, e desaparece em `+9` dias.
4. **Patamar Macroeconômico:** em escala logarítmica, o **PIB per capita nominal em USD (`NY.GDP.PCAP.CD`)** explica **$R^2 = 0{,}99949$** da variação inter-países e inter-anual; o **CPI (`FP.CPI.TOTL`)** explica o drift idiossincrático entre países (**$r = +0{,}8493$**); e o **PIB real constante (`NY.GDP.PCAP.KD`)** explica a maior parte do ciclo global comum $G(t)$ (**$r = +0{,}7403$**).

---

## 3. Por que a V1 travou em `0,06648` e como a **V2** corrigiu 5 gargalos

Ao auditar os resíduos do treino `2010–2016` contra o piso teórico de ruído diário (`~4,13%` de MAPE mínimo irreduzível), encontramos **5 falhas estruturais concretas na V1**:

1. **Contaminação bienal no volume total (Fatoração $S_{ADE}$):**
   * *Na V1:* dividíamos `PRODUTO_B` por `mix['PRODUTO_B']` normalizado para soma `1`. Como `B` e `C` têm ciclo de 2 anos e a soma força todos a somarem `1`, o volume diário calculado ficava contaminado por uma onda bienal espúria de `±1,56%` entre anos pares e ímpares.
   * *Na V2:* dividimos os 5 produtos por **$S_{ADE}(d) = Y_A(d) + Y_D(d) + Y_E(d)$** (que só têm ciclo de 1 ano, sem componente bienal), ajustamos harmônicos `365,25d` em `A/D/E` e `730,5d` em `B/C`, e estimamos $V_{\text{base}}$ somando `B+C+D+E`. Isso cancela $G(t)$, PIB e calendário dia a dia sem nenhum viés.
2. **Feriados incompletos e eventos ruidosos (`holidays`):**
   * *Na V1:* usava `observed=False` (perdendo dias compensatórios oficiais em Canadá, Quênia e Singapura), excluía a Epifania (`06/jan`) na Finlândia/Itália, incluía eleições únicas (`Polling Day`, `Election Day`), o feriado abolido de `4/nov` na Itália, `Good Friday` no Canadá (efeito empírico médio de apenas `+0,5%` nos 7 anos) e perdia dois feriados recorrentes quenianos ausentes na biblioteca entre 2010–2017 (*Eid al-Adha* e *Moi Day* `10/out`). Além disso, a curva `23/dez–10/jan` era global, embora os países tenham amplitudes ligeiramente diferentes no Ano Novo.
   * *Na V2:* ativamos `observed=True`, filtramos eventos políticos pontuais, preservamos a Epifania, incluímos *Moi Day* (`10/out`) e *Eid al-Adha* (pelas datas lunares oficiais de Singapura) no Quênia e permitimos ajuste de fim de ano por país.
3. **Viés do piso inteiro `floor(x)` nas séries pequenas (Correção `+0,5 / -0,5`):**
   * *Prova irrefutável na Seção 7 de `starter.ipynb`:* no dado bruto, a fatia média de `LOJA_DESCONTO` é `0,18477` no Canadá, `0,18469` na Finlândia, `0,18456` na Itália, `0,18474` na Noruega, `0,18478` em Singapura — mas cai para **`0,18086` no Quênia** porque truncar inteiros (`floor`) subtrai `~0,5` unidade por dia, pesando `~6%` quando a média é `~8` unidades! Ao somar **`+0,5` no treino**, o Quênia pula exatamente para **`0,18478`** (igualando os outros 5 países até a 4ª casa decimal!). Subtrair `-0,5` na previsão corrige esse viés com zero hiperparâmetros.
4. **Reversão brusca do ciclo global $G(t)$ na virada de 2017:**
   * *Na V1:* após o `PIB_usd`, a V1 projetava um nível médio plano para o fator global comum, ignorando que o resíduo global limpo $G(t)$ acompanha o **PIB real constante (`NY.GDP.PCAP.KD`, $r = +0{,}7403$)** e tem forte persistência mensal (`autocorr = +0,7687`), tendo fechado o 4º trimestre de 2016 em **`+3,41%`** acima da média `2010–2016`. Assim, a V1 subestimou 2017 em `~4%`.
   * *Na V2:* modelamos a componente macro global com **`log(PIB_real_const)`** regularizado (`alpha=2,0`) + decaimento **`AR(1)` (`phi=0,60`)** sobre o resíduo dos últimos 90 dias (`r_last = +2,47%` no corte final), reservando o `CPI_rel` exclusivamente para a divergência relativa entre países (`beta_cpi_rel = 0,1059`).
5. **Desacoplamento macro em árvores (`HGBR`), `Huber` e `Prophet`:**
   * Durante a validação da V2, observamos que passar `log(PIB_real)` sem regularização em painel diretamente ao `Prophet` por país gerava *overfitting* (`6,13%` Geral). Desacoplar antes o termo macro global regularizado em `Prophet`, `Huber` e `HGBR` — e no `HGBR` também subtrair `log(M)` para a árvore focar só nas interações L1 não lineares — reduziu todas as 5 famílias para `4,368%–4,458%`!

---

## 4. A escada completa de evolução (Validação Temporal Unificada)

Todos os números abaixo foram executados e verificados no mesmo protocolo de 4 cortes temporais (`2013`, `2014`, `2015`, `2016`) em [starter.ipynb](starter.ipynb):

| Etapa / Modelo | Local Geral (3a) | Local Ano 1 | Local Anos 2–3 | Corte `2015→1a` | Kaggle Public LB |
| --- | ---: | ---: | ---: | ---: | ---: |
| **1. Ingênuo sazonal (`364d`)** | `12,629%` | `8,226%` | `14,834%` | `8,316%` | — |
| **2. Decomposição Multiplicativa (Seção 5)** | `10,497%` | `6,106%` | `12,696%` | `5,279%` | `0,11965` |
| **3. + Calendário `Prophet` + Feriados `[0,+9]`** | `10,342%` | `5,882%` | `12,576%` | `5,028%` | `0,11763` |
| **4. + Ciclo Global `AR(1)` (sem externos)** | `9,240%` | `5,736%` | `10,996%` | `5,657%` | `0,10723` |
| **5. V1 · + PIB per capita USD (sem CPI)** | `4,750%` | `4,461%` | `4,895%` | `4,685%` | `0,07650` |
| **6. V1 · + PIB nominal + CPI (5 Arq)** | `4,695%` | `4,553%` | `4,766%` | `4,452%` | `0,06648` |
| **7. V2 · Ensemble Final (5 Arq · S_ADE + Macro Real + AR1)** | **`4,358%`** | **`4,180%`** | **`4,447%`** | **`4,345%`** | **`0,04671`** |

### Desempenho individual das 5 arquiteturas na V2 (todas sem redes neurais)

```mermaid
flowchart LR
    IN["Treino (+0,5) + Feriados V2 (observed=True) + World Bank (PIB_usd, PIB_real, CPI_rel)"] --> TARGET["Base limpa via fatoração S_ADE + macro global regularizado"]
    TARGET --> M1["1. Decomp S_ADE + Macro Real + AR(1) (4,368%)"]
    TARGET --> M2["2. SARIMAX(1,0,0) + exog GDP_const (4,416%)"]
    TARGET --> M3["3. Prophet flat + Macro Real + AR(1) (4,458%)"]
    TARGET --> M4["4. Huber Global + Macro Real + AR(1) (4,371%)"]
    TARGET --> M5["5. HGBR L1 sobre resíduo + Macro Real + AR(1) (4,428%)"]
    M1 --> ENS["Média Geométrica Igualitária (1/5 cada) -> 4,358% Geral | 4,180% Ano 1"]
    M2 --> ENS
    M3 --> ENS
    M4 --> ENS
    M5 --> ENS
```

| Arquitetura V2 | Local Geral (3a) | Ano 1 | Anos 2–3 | Corte `2014→2a` | Corte `2015→1a` |
| --- | ---: | ---: | ---: | ---: | ---: |
| **1. Decomp $S_{ADE}$ + Macro Real (`Ridge`) + `AR(1)`** | `4,368%` | **`4,174%`** | `4,466%` | `4,913%` | **`4,331%`** |
| **2. `SARIMAX(1,0,0)` mensal + exógeno `GDP_const`** | `4,416%` | `4,246%` | `4,501%` | **`4,842%`** | `4,377%` |
| **3. `Prophet(flat)` + Macro Real + `CPI_rel` + `AR(1)`** | `4,458%` | `4,178%` | `4,599%` | `4,947%` | `4,409%` |
| **4. `HuberRegressor` Global (`90` séries) + Macro + `AR(1)`** | `4,371%` | `4,202%` | `4,455%` | `4,908%` | `4,429%` |
| **5. `HistGradientBoostingRegressor` (`loss=absolute_error`)** | `4,428%` | `4,261%` | `4,512%` | `4,914%` | `4,384%` |
| **`V2 · Ensemble Final (5 Arq, 1/5 cada)`** | **`4,358%`** | `4,180%` | **`4,447%`** | `4,876%` | `4,345%` |

---

## 5. Exemplo numérico real (`starter.ipynb`, Seção 9)

Parâmetros globais estimados no treino completo `2010–2016`: `b_gc = 0,6021`, `beta_cpi_rel = 0,1059`, `r_last = +2,47%`, `sar_phi = 0,831`. Na média dos 6 países, a V2 corrige a subprevisão da V1 (`0,06648`) em **`+4,06%` (2017)**, **`+2,56%` (2018)** e **`+4,69%` (2019)**.

Previsões reais em 3 datas de 2017 para `CANADA | LOJA_DESCONTO | PRODUTO_B`:

| Data (2017) | Contexto | `Vol_base` | `Cal` | `Loja` | `Mix_S_ADE` | 1_Decomp | 2_SARIMAX | 3_Prophet | 4_Huber | 5_HGBR_L1 | **Ensemble_V2** |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **2017-01-01 (Dom)** | Ano Novo + Domingo | `4.253,86` | `1,3999` | `0,1847` | `0,8918` | `980,50` | `983,18` | `970,41` | `963,33` | `995,72` | **`978,57`** |
| **2017-06-15 (Qui)** | Quinta-feira comum | `4.232,34` | `0,9266` | `0,1847` | `0,9491` | `687,05` | `685,76` | `684,03` | `687,79` | `682,26` | **`685,38`** |
| **2017-07-06 (Qui)** | **+5d pós-*Canada Day*** | `4.229,95` | `0,9878` | `0,1847` | `0,9595` | `740,04` | `738,29` | `743,65` | `741,86` | `745,66` | **`741,90`** |

---

## 6. Arquivos preservados no repositório

* **Entrega principal atualizada (V2):** [starter.ipynb](starter.ipynb) + [submission.csv](submission.csv) (`98.550` linhas, idêntico a `submission_v2_ensemble.csv`, reprodutível offline com `RANDOM_STATE = 42`).
* **Histórico completo preservado em `starter_tp2/`:**
  * Submissões: `submission_1.csv`, `submission_prophet.csv` (`0,11763`), `submission_sem_externos.csv` (`0,10723`), `submission_pib_ensemble.csv` (`0,07650`), `submission_pib_perm_cpi.csv` (`0,08023`), `submission_pib_cpi.csv` (`0,06648`), `submission_pib_cpi_polido.csv` e `submission_v2_ensemble.csv` (`0,04671`).
  * Notebooks anteriores e dados de auditoria: `experimentos_modelos.ipynb`, `experimento_autoencoder.ipynb`, `experimento_prophet.ipynb`, `experimento_melhorias.ipynb`, `modelo_final_ensemble.ipynb`, além de `data/world_bank_macro.csv`, `data/world_bank_gdp_pcap.csv` e `data/world_bank_gdp_2009_2019.csv`.
