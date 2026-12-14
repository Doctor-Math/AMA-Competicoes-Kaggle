# Guia de estudo — Previsão de vendas diárias com o Ensemble V3

A V3 calibra o nível das previsões do ensemble V2 e arredonda o resultado para unidades inteiras. Na validação temporal de três anos, o MAPE caiu de **4,358% para 4,184%**. No placar público de 2017, o MAPE caiu de **4,671%** na V2 para **4,301%** na V3 (`0,04301`), uma redução de **0,370 ponto percentual**. [Notebook principal](starter.ipynb) · [CSV V3](submission.csv) · [CSV V2](submission_v2_ensemble.csv)

Para estudar o projeto, siga a ordem do guia. Comece pela decomposição e pelos valores ausentes, depois entenda o papel de cada modelo da V2. Por fim, refaça a calibração da V3 e leia os resultados por horizonte.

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

A análise exploratória mostra que os dados seguem uma estrutura multiplicativa aproximada de **4 fatores**:

$$\text{Vendas}(d, c, l, p) \;\approx\; \underbrace{\text{Patamar do País}(c, d)}_{\text{PIB nominal + PIB real + CPI rel + AR(1)}} \;\times\; \underbrace{\text{Calendário}(d, c)}_{\text{Dia da semana + EOY por país + Onda [0,+9]}} \;\times\; \underbrace{\text{Fatia da Loja}(l)}_{\text{Constante universal}} \;\times\; \underbrace{\text{Mix do Produto}(d, p)}_{\text{Fatoração } S_{ADE}}$$

1. **Fatia da Loja (invariância universal):** nos países completos (e em todos os 6 após a correção `+0,5`), a divisão entre lojas é praticamente constante ao longo dos 7 anos: `LOJA_DESCONTO ≈ 18,48%`, `LOJA_ECONOMICA ≈ 37,37%`, `LOJA_PREMIUM ≈ 44,15%`.
2. **Mix de Produtos:** `PRODUTO_A`, `D` e `E` possuem sazonalidade **anual (`365,25` dias)**, enquanto `PRODUTO_B` (`5,45%` de amplitude) e `PRODUTO_C` (`6,98%`) possuem forte ciclo **bienal (`730,5` dias)**.
3. **Calendário e Onda Pós-Feriado `[0, +9]` dias:** fins de semana crescem com pico no domingo, há pico de fim de ano (`23/dez–10/jan`), e os feriados nacionais geram uma **onda pós-feriado em sino** que começa no próprio dia (`+0d`), atinge `+6%` a `+8%` entre `+4` e `+5` dias depois, e desaparece em `+9` dias.
4. **Patamar Macroeconômico:** em escala logarítmica, o **PIB per capita nominal em USD (`NY.GDP.PCAP.CD`)** explica **$R^2 = 0{,}99949$** da variação inter-países e inter-anual; o **CPI (`FP.CPI.TOTL`)** explica o drift idiossincrático entre países (**$r = +0{,}8493$**); e o **PIB real constante (`NY.GDP.PCAP.KD`)** explica a maior parte do ciclo global comum $G(t)$ (**$r = +0{,}7403$**).

---

## 3. Por que a V1 travou em `0,06648` e como a **V2** corrigiu 5 gargalos

A análise dos resíduos de `2010–2016` motivou cinco mudanças na V2.

1. **Contaminação bienal no volume total (Fatoração $S_{ADE}$):**
   * *Na V1:* dividíamos `PRODUTO_B` por `mix['PRODUTO_B']` normalizado para soma `1`. Como `B` e `C` têm ciclo de 2 anos e a soma força todos a somarem `1`, o volume diário calculado ficava contaminado por uma onda bienal espúria de `±1,56%` entre anos pares e ímpares.
   * *Na V2:* dividimos os 5 produtos por **$S_{ADE}(d) = Y_A(d) + Y_D(d) + Y_E(d)$** (que só têm ciclo de 1 ano, sem componente bienal), ajustamos harmônicos `365,25d` em `A/D/E` e `730,5d` em `B/C`, e estimamos $V_{\text{base}}$ somando `B+C+D+E`. Se a decomposição multiplicativa vale, a razão elimina os fatores comuns de nível e calendário. O volume recuperado continua sendo uma estimativa.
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

| Etapa / Modelo | Local Geral (3a) | Local Ano 1 | Local Anos 2–3 | Val. 2016 (1 ano) | Kaggle Public LB |
| --- | ---: | ---: | ---: | ---: | ---: |
| **1. Ingênuo sazonal (`364d`)** | `12,629%` | `8,226%` | `14,834%` | `8,316%` | — |
| **2. Decomposição Multiplicativa (Seção 5)** | `10,497%` | `6,106%` | `12,696%` | `5,279%` | `0,11965` |
| **3. + Calendário `Prophet` + Feriados `[0,+9]`** | `10,342%` | `5,882%` | `12,576%` | `5,028%` | `0,11763` |
| **4. + Ciclo Global `AR(1)` (sem externos)** | `9,240%` | `5,736%` | `10,996%` | `5,657%` | `0,10723` |
| **5. V1 · + PIB per capita USD (sem CPI)** | `4,750%` | `4,461%` | `4,895%` | `4,685%` | `0,07650` |
| **6. V1 · + PIB nominal + CPI (5 Arq)** | `4,695%` | `4,553%` | `4,766%` | `4,452%` | `0,06648` |
| **7. V2 · Ensemble Final (5 Arq · S_ADE + Macro Real + AR1)** | **`4,358%`** | **`4,180%`** | **`4,447%`** | **`4,345%`** | **`0,04671`** |
| **8. V3 · V2 calibrada e arredondada** | **`4,184%`** | **`4,117%`** | **`4,217%`** | **`4,142%`** | **`0,04301`** |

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

| Arquitetura V2 | Local Geral (3a) | Ano 1 | Anos 2–3 | Val. 2015–2016 (2 anos) | Val. 2016 (1 ano) |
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

## 6. Como a V3 calibra a previsão

A V2 combina cinco previsões por média geométrica. Em log, isso equivale a dar peso de 20% a cada modelo. A V3 reutiliza essa previsão por loja, produto, país e dia. Para corrigir seu nível sem treinar um sexto modelo, calcula duas diferenças em log em relação à decomposição da V2.

1. **Nível global.** Extraímos do treino o componente comum aos seis países após retirar calendário e PIB nominal per capita. Usamos a mediana dos últimos 90 dias como nível inicial. A partir daí, aplicamos a variação acumulada da média geométrica do PIB real per capita dos seis países em relação ao último ano de treino, com elasticidade unitária. Um crescimento de 2% nessa média dá um aumento de 2% no fator comum. A hipótese reduz a dependência de um coeficiente ajustado com poucos anos.
2. **Nível relativo por país.** Ancoramos o país na mediana do seu último ano observado, depois de remover o componente comum. A variável explicativa é o log do CPI do país menos a média dos seis logs de CPI no mesmo ano. Ajustamos um único coeficiente por mínimos quadrados entre as variações anuais do desvio de vendas e as do CPI relativo, usando os países em conjunto. Durante a previsão, multiplicamos esse coeficiente pela variação do CPI relativo desde o último ano do treino e somamos o resultado à âncora.
3. **Unidades inteiras.** Aplicamos os dois ajustes antes de arredondar. Uma unidade representa uma fração grande das vendas no Quênia, por isso a decisão foi avaliada pelo MAPE. A meia unidade compensa o truncamento presumido na geração dos dados e já existia na V2. O arredondamento da previsão final é a decisão nova.

Se $p_2$ é a previsão do ensemble V2 e $\Delta_g$, $\Delta_c$ são as diferenças de nível em log, temos

$$p_3 = \max\left(1,\operatorname{round}\left[(p_2+0{,}5)\exp(\Delta_g+\Delta_c)-0{,}5\right]\right).$$

No primeiro registro do teste (ID `230130`), a previsão V2 é **152,1203** e a V3 exporta **154**. O modelo usa as mesmas correções de nível para as lojas e produtos de um país no mesmo dia, com diferenças discretas depois do arredondamento.

### O que cada mudança acrescentou

| Variante | Ano 1 | Ano 2 | Ano 3 | Anos 2–3 | Geral |
| --- | ---: | ---: | ---: | ---: | ---: |
| V2 | 4,180% | 4,393% | 4,501% | 4,447% | 4,358% |
| V2 arredondada | 4,109% | 4,336% | 4,443% | 4,390% | 4,296% |
| V2 arredondada + nível por país | **4,101%** | 4,322% | 4,426% | 4,374% | 4,283% |
| V2 arredondada + nível global | 4,125% | 4,173% | 4,295% | 4,234% | 4,198% |
| **V3 completa** | 4,117% | **4,162%** | **4,272%** | **4,217%** | **4,184%** |

O arredondamento sozinho reduziu o MAPE no Quênia de **4,939% para 4,552%** nos dois cortes principais. Somar as duas correções melhorou o erro geral nos seis países. A versão com ajuste por país e arredondamento teve a melhor média no primeiro ano entre as variantes da tabela. Escolhemos a V3 completa pelo menor MAPE no conjunto dos três anos.

Também testamos manter o desvio global recente sobre a curva macro original da V2. Com arredondamento e ajuste por país, essa projeção atingiu 4,084% no primeiro ano e 4,719% no terceiro. Ajustar feriados sobrepostos trouxe ganhos inconsistentes entre cortes.

## 7. Como ler a validação e suas limitações

Em cada corte, estimamos os parâmetros apenas com vendas anteriores à data inicial da validação. Projetamos todos os dias da janela sem atualizar o modelo com as vendas desses dias. O MAPE local agrega as linhas com alvo observado. Os dois cortes com três anos completos formam a tabela por horizonte.

| Treino | Validação | MAPE V2 | MAPE V3 |
| --- | --- | ---: | ---: |
| 2010–2012 | 2013–2015 | 4,273% | **4,174%** |
| 2010–2013 | 2014–2016 | 4,442% | **4,193%** |
| 2010–2014 | 2015–2016 | 4,876% | **4,337%** |
| 2010–2015 | 2016 | 4,345% | **4,142%** |
| 2010–2011 | 2012–2014, verificação adicional | 5,131% | **4,909%** |

- **Horizontes.** O primeiro ano aproxima a distância do placar público. Os anos 2–3 aproximam a distância do privado. As janelas históricas se sobrepõem, portanto os cortes compartilham parte das observações.
- **Censura.** O MAPE local usa os rótulos presentes no treino. A avaliação das vendas observadas abaixo ou perto dos limiares pode diferir no Kaggle porque os dias sem rótulo ficam fora do cálculo local.
- **Dados externos.** Em todas as versões com macro, usamos indicadores anuais já realizados do Banco Mundial, inclusive nos anos avaliados. A validação mede o desempenho condicionado a esses indicadores. Em uma aplicação em tempo real, seria preciso usar projeções disponíveis na data do corte. A seção 11 do notebook declara as séries macro, a fonte dos feriados e o uso de IA. [Banco Mundial](https://data.worldbank.org/) · [Notebook](starter.ipynb)
- **Placar.** O público corresponde a 2017 e o privado a 2018–2019. O envio de `submission.csv` da V3 obteve `0,04301` no público. O resultado privado ainda está em aberto.

## 8. Como reproduzir e se preparar para explicar

1. Abra `starter.ipynb` na pasta `starter_tp2`, com `data/train.csv` e `data/test.csv` disponíveis. Selecione um kernel Python com NumPy, pandas, Matplotlib, scikit-learn, statsmodels, Prophet e holidays.
2. Reinicie o kernel e execute todas as células em ordem. O notebook usa `RANDOM_STATE = 42`. Confira a escada de modelos na seção 8, a previsão exemplo na seção 9 e a tabela de calibração da V3 na seção 10.
3. A célula final de previsão gera `submission.csv` com as colunas `id,num_sold`, 98.550 previsões inteiras positivas e a mesma ordem de IDs do teste.

### Perguntas para revisar

- **Por que 364 dias no baseline?** São 52 semanas completas. Isso mantém o dia da semana e oferece uma referência simples.
- **Por que usar A, D e E para estimar o mix?** A soma desses produtos serve de referência anual para medir as participações relativas e separar o ciclo bienal de B e C.
- **Por que modelos diferentes no ensemble?** A decomposição explicita os fatores, o SARIMAX estima a persistência mensal, o Prophet ajusta calendário por país, o Huber reduz a influência de extremos e as árvores capturam interações no resíduo. A média geométrica agrega os cinco na escala logarítmica.
- **Qual é a diferença entre somar meia unidade e arredondar?** A primeira operação ajusta o nível estimado antes de modelar. A segunda converte a previsão final para a unidade em que as vendas são registradas.
- **Qual hipótese mais importa a três anos?** A trajetória do nível global, cuja projeção depende do PIB real. Um cenário macro incorreto afeta todas as séries. Nos cortes locais, a correção global com arredondamento concentrou a maior parte do ganho da V3.

[Notebook principal](starter.ipynb) · [Submissão V3](submission.csv) · [Submissão V2](submission_v2_ensemble.csv)
