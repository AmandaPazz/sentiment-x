# Sentiment X — Análise de Sentimentos no X/Twitter

Projeto acadêmico (disciplina de Processamento de Linguagem Natural) que simula a interface do X/Twitter e classifica
o sentimento de tweets em tempo real como **positivo**, **neutro** ou **negativo**,
usando um modelo de Regressão Logística treinado sobre o dataset Sentiment140.

A aplicação sorteia "trending topics" plausíveis para 2009 (ano dos tweets do dataset),
filtra tweets reais do conjunto de holdout relacionados a cada tópico e classifica cada
um deles com o modelo, nunca usando o rótulo original do dataset e exibindo tudo em
uma interface que imita a experiência do X.

## Sumário

- [Screenshots](#screenshots)
- [Como executar](#como-executar)
- [Rodar os testes](#rodar-os-testes)
- [Avaliar o modelo](#avaliar-o-modelo)
- [Retreinar o modelo](#retreinar-o-modelo-opcional)
- [Estrutura do projeto](#estrutura-do-projeto)
- [Arquitetura do projeto](#arquitetura-do-projeto)
- [Técnicas de PLN utilizadas](#técnicas-de-pln-utilizadas)
- [Classificação geral do tópico](#classificação-geral-unificada)
- [Limitações](#limitações)
- [Relatório final](#relatório-final)
- [Ferramentas e tecnologias](#ferramentas-e-tecnologias)
- [Referências acadêmicas](#referências-acadêmicas)
- [Equipe](#equipe)

## Screenshots

| Tela inicial ("Em Alta") | Detalhe do tópico |
| --- | --- |
| ![Tela inicial com a lista de trending topics](docs/screenshots/tela-inicial.jpg) | ![Detalhe de um tópico com distribuição de sentimento e índice ponderado](docs/screenshots/detalhe-topico.jpg) |

## Como executar

O dataset Sentiment140 e o modelo treinado já estão incluídos no projeto. Portanto,
não é necessário baixar o dataset nem treinar o modelo novamente.

1. Instale as dependências:

```powershell
python -m pip install -r requirements.txt
```

2. Execute a aplicação:

```powershell
python src/app.py
```

3. Acesse no navegador:

```text
http://127.0.0.1:5000
```

## Rodar os testes

```powershell
python -m unittest discover -s tests -v
```

## Avaliar o modelo

```powershell
python src/avaliar_modelo.py
```

Os resultados variam a cada execução pois 500 tweets são amostrados aleatoriamente do
conjunto de teste (holdout). Isso é intencional, para demonstrar a generalização do
modelo em diferentes amostras, e não uma amostra decorada.

Também é possível tornar a amostra reproduzível, avaliar todo o holdout (320 mil tweets)
ou testar um arquivo manual de 3 classes (`0`, `2`, `4`):

```powershell
python src/avaliar_modelo.py --amostra 500 --seed 42
python src/avaliar_modelo.py --completo
python src/avaliar_modelo.py --manual data/testdata.manual.2009.06.14.csv
```

## Retreinar o modelo (opcional)

Para treinar novamente o modelo utilizando o dataset presente na pasta `data/`:

```powershell
python src/classifier.py
```

Também é possível treinar com uma amostra menor, para testar o pipeline mais rápido:

```powershell
python src/classifier.py --amostra 50000
```

## Estrutura do projeto

```text
sentiment-x/
├── data/                        # Dataset Sentiment140, pool de tweets e amostra de teste
├── models/                      # Modelo treinado (TF-IDF + Regressão Logística)
├── docs/
│   ├── relatorio-final.pdf      # Relatório final da disciplina
│   └── screenshots/             # Imagens usadas neste README
├── src/
│   ├── app.py                   # Servidor Flask e regras de classificação/agregação
│   ├── classifier.py            # Treinamento do pipeline TF-IDF + Regressão Logística
│   ├── preprocessor.py          # Limpeza e normalização dos tweets
│   ├── runtime_config.py        # Limite de threads das bibliotecas numéricas
│   ├── avaliar_modelo.py        # Avaliação do modelo no terminal (métricas + exemplos)
│   ├── templates/               # HTML da interface
│   └── static/                  # CSS, JavaScript e bibliotecas front-end
├── tests/                       # Testes automatizados (unittest)
├── requirements.txt
└── README.md
```

## Arquitetura do projeto

A arquitetura separa o **fluxo offline** (treinamento e avaliação no holdout) do **fluxo em tempo real** (servidor Flask e interface web). Em produção, `src/app.py` pré-indexa os 25 tópicos em memória e classifica os textos sob demanda com o pipeline treinado, nunca consultando o `sentiment_label` original do `tweets_pool.csv`.

```mermaid
flowchart TB
    subgraph Offline["Fluxo Offline (Treino e Avaliação)"]
        DS["Sentiment140 (1.6M tweets)"] --> TR["src/classifier.py (split 80/20 estratificado)"]
        TR --> MOD["models/sentiment_pipeline.joblib (TF-IDF + Regressão Logística)"]
        TR --> POOL["data/tweets_pool.csv (320k holdout)"]
        MOD --> EVAL["src/avaliar_modelo.py (Métricas, Calibração ECE/Brier e Rich)"]
        POOL --> EVAL
    end

    subgraph Backend["Backend Flask e Pipeline de PLN (Tempo Real)"]
        POOL -.->|"carrega texto (ignora sentiment_label)"| IDX["obter_indices_topicos (pré-indexação dos 25 tópicos + Lock)"]
        MOD --> INF["prever_sentimento (predict_proba) + explicar_sentimento (XAI)"]
        IDX -->|"amostra até 200 tweets/tópico"| PREP["src/preprocessor.py (limpar_tweet)"]
        PREP --> INF
        INF --> AGG["calcular_indice_sentimento (2p - 1) + classificar_sentimento_geral"]
        AGG --> API["Rotas Flask: /, /paravoce, /refresh, /topic/<nome>, /classify"]
    end

    subgraph Frontend["Interface Web (HTML / CSS / JS)"]
        API <--> EM["Em Alta (cards + tendências laterais)"]
        API <--> DET["Detalhe do Tópico (alerta + Donut/Gauge Plotly + 20 tweets com XAI)"]
        API <--> PV["Para Você (compositor ao vivo + localStorage + Chart.js)"]
    end
```

## Técnicas de PLN utilizadas

- Tokenização e limpeza de texto (menções, links, hashtags, marcador de RT)
- Tratamento de negações, incluindo negações de duas palavras ("did not" → "not") e
  marcação de escopo de negação (`not_good`, `not_deserve`, ...)
- Reforço manual de sinais de sentimento fortes antes da vetorização
- Vetorização TF-IDF com unigramas e bigramas
- Classificação por Regressão Logística com inferência em passagem única e explicabilidade
  linear por termo (`TF-IDF × peso` do modelo)
- Pré-indexação dos 25 tópicos em memória para filtragem instantânea sobre os 320 mil tweets
- Análise de sentimento agregada por índice contínuo de polaridade esperada (`2p - 1`,
  escala de `-100` a `+100`) sobre amostra ampliada (até 200 tweets por tópico), eliminando
  descontinuidades na borda da faixa neutra

## Classificação geral unificada

O badge do tópico, a cor dos indicadores laterais e o medidor bipolar usam a mesma função de
backend (`classificar_sentimento_geral`). A decisão é feita pelo índice contínuo em escala
de `-100` a `+100` (derivado da média de `2p - 1`, onde `p` é a probabilidade positiva):

- índice menor que -5: **Negativo**
- índice entre -5 e +5, inclusive: **Neutro**
- índice maior que +5: **Positivo**

As porcentagens de tweets positivos, neutros e negativos são usadas apenas para
explicar a distribuição no texto do badge, nunca para substituir a classificação
feita pelo índice.

## Limitações

- Modelo treinado no Sentiment140 (tweets de 2009 rotulados por emojis)
- Ironia e sarcasmo não são detectados
- Expressões idiomáticas com negação podem ser mal interpretadas
- Gírias e termos modernos podem não estar no vocabulário do modelo

## Relatório final

O relatório completo da disciplina, com metodologia, resultados e discussão, está em
[`docs/relatorio-final.pdf`](docs/relatorio-final.pdf).

## Ferramentas e tecnologias

**Linguagens e bibliotecas**

- Python
- pandas / NumPy
- scikit-learn (TF-IDF + Regressão Logística)
- Flask
- joblib
- rich

**Front-end**

- HTML / CSS / JavaScript
- Chart.js
- Plotly

**Apoio ao desenvolvimento**

- Codex
- Claude

## Referências acadêmicas

- **Go, A., Bhayani, R., & Huang, L. (2009).** *Twitter Sentiment Classification using Distant Supervision.* Stanford Technical Report.
- **Wang, S., & Manning, C. D. (2012).** *Baselines and Bigrams: Simple, Good Sentiment and Topic Classification.* Proceedings of ACL 2012.
- **Saif, H., Fernández, M., He, Y., & Alani, H. (2014).** *On Stopwords, Filtering and Data Sparsity for Sentiment Analysis of Twitter.* LREC 2014.
- **Wiegand, M. et al. (2010) / Councill, I. et al. (2010) / Reitan, J. et al. (2015).** *Negation Scope Detection for Twitter Sentiment Analysis.*
- **González, P., Castaño, A., Chawla, N. V., & del Coz, J. J. (2017).** *A Review on Quantification Learning.* ACM Computing Surveys, 50(5).
- **Symeonidis, S., Effrosynidis, D., & Arampatzis, A. (2018).** *A comparative evaluation of pre-processing techniques and their interactions for twitter sentiment analysis.* Expert Systems with Applications, 110.

## Equipe

- [Amanda Paz](https://github.com/AmandaPazz)
- [Willian Rullian](https://github.com/WillianRullian)
- [Ana Clara](https://github.com/anaclarav)
- [Luan Lelis](https://github.com/luanlelis12)
