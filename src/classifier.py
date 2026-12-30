"""
Classificador de sentimentos treinado no Sentiment140.

Monta o pipeline de vetorização TF-IDF + Regressão Logística, treina,
avalia, salva o modelo em disco e expõe funções de predição e explicabilidade
linear para uso da aplicação web (Flask) e scripts de avaliação.
"""

try:
    from runtime_config import (
        configurar_bibliotecas_numericas,
        limitar_bibliotecas_ja_carregadas,
    )
except ImportError:  # pragma: no cover - suporte a `python -m src.*`
    from src.runtime_config import (
        configurar_bibliotecas_numericas,
        limitar_bibliotecas_ja_carregadas,
    )

# Precisa executar antes de importar Pandas, NumPy, SciPy ou Scikit-learn.
configurar_bibliotecas_numericas()

import argparse
import html
from pathlib import Path

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

try:
    from preprocessor import limpar_tweet
except ImportError:  # pragma: no cover - suporte a `python -m src.*`
    from src.preprocessor import limpar_tweet

# Garante o limite mesmo se NumPy/OpenBLAS tiver sido pré-carregado.
limitar_bibliotecas_ja_carregadas()

RAIZ_PROJETO = Path(__file__).resolve().parent.parent
CAMINHO_MODELO = RAIZ_PROJETO / "models" / "sentiment_pipeline.joblib"
CAMINHO_DATASET_PADRAO = RAIZ_PROJETO / "data" / "training.1600000.processed.noemoticon.csv"
CAMINHO_POOL_TWEETS = RAIZ_PROJETO / "data" / "tweets_pool.csv"

# o csv do Sentiment140 não vem com cabeçalho, essas são as colunas originais
COLUNAS_SENTIMENT140 = ["target", "id", "date", "flag", "user", "text"]


def construir_pipeline() -> Pipeline:
    """Monta o pipeline de vetorização TF-IDF + Regressão Logística."""
    return Pipeline([
        ("tfidf", TfidfVectorizer(
            max_features=50_000,  # limita o vocabulário pra não estourar memória com 1.6M tweets
            # unigramas e bigramas: o bigrama pega padrões de duas palavras que um
            # unigrama sozinho perde (tipo "very good" vs só "good"). isso soma com
            # o preprocessor.py, que já junta negação + palavra num token só (not_good)
            ngram_range=(1, 2),
            stop_words="english",
        )),
        ("classifier", LogisticRegression(max_iter=1000)),
    ])


def carregar_dataset(caminho_csv: Path, tamanho_amostra: int | None = None) -> pd.DataFrame:
    """Carrega o Sentiment140 e converte os rótulos originais (0/4) para (0/1)."""
    df = pd.read_csv(
        caminho_csv,
        encoding="latin-1",
        names=COLUNAS_SENTIMENT140,
        header=None,
    )

    # no dataset original: 0 = negativo, 4 = positivo (não há neutro nos dados de treino)
    df = df[df["target"].isin([0, 4])].copy()
    df["classe"] = (df["target"] == 4).astype(int)

    if tamanho_amostra is not None and tamanho_amostra < len(df):
        df = df.sample(n=tamanho_amostra, random_state=42)

    # decodifica entidades HTML (&amp;, &quot;...) ANTES de mais nada. isso
    # precisa acontecer aqui, na coluna "text" original, e não só dentro do
    # limpar_tweet -- porque é essa coluna "text" (não a texto_limpo) que
    # depois vai pro tweets_pool.csv e é exibida na interface. se só
    # decodificássemos dentro do limpar_tweet, o texto usado pra CLASSIFICAR
    # ficaria certo, mas o texto MOSTRADO na tela continuaria com as entidades
    df["text"] = df["text"].astype(str).apply(html.unescape)

    df["texto_limpo"] = df["text"].apply(limpar_tweet)
    return df


def salvar_pool_tweets(df_holdout: pd.DataFrame) -> None:
    """
    Salva os 20% de holdout como pool de tweets reais pro app usar na interface.

    Guardamos o texto original (não o limpo) porque é isso que queremos exibir
    pro usuário, e o rótulo original do dataset só fica ali de referência —
    o app NUNCA usa esse rótulo, ele classifica o texto de novo em tempo real.
    """
    df_pool = pd.DataFrame({
        "user": df_holdout["user"],
        "text": df_holdout["text"],
        "sentiment_label": df_holdout["classe"].map({0: "negative", 1: "positive"}),
    })

    CAMINHO_POOL_TWEETS.parent.mkdir(parents=True, exist_ok=True)
    df_pool.to_csv(CAMINHO_POOL_TWEETS, index=False)


def treinar_modelo(caminho_csv: Path, tamanho_amostra: int | None = None) -> dict:
    """
    Treina o pipeline e retorna as métricas de avaliação.

    Separamos 20% do dataset como holdout ANTES de treinar. Esse holdout nunca
    é visto pelo modelo durante o treino: ele serve tanto pra avaliação quanto
    de pool de tweets reais (data/tweets_pool.csv) pra exibir na interface,
    garantindo que o app sempre classifica texto que o modelo nunca viu.
    """
    df = carregar_dataset(caminho_csv, tamanho_amostra)

    df_treino, df_holdout = train_test_split(
        df, test_size=0.2, random_state=42, stratify=df["classe"],
    )

    salvar_pool_tweets(df_holdout)

    pipeline = construir_pipeline()
    pipeline.fit(df_treino["texto_limpo"], df_treino["classe"])

    y_pred = pipeline.predict(df_holdout["texto_limpo"])

    metricas = {
        "acuracia": accuracy_score(df_holdout["classe"], y_pred),
        "precisao": precision_score(df_holdout["classe"], y_pred),
        "recall": recall_score(df_holdout["classe"], y_pred),
        "f1": f1_score(df_holdout["classe"], y_pred),
        "matriz_confusao": confusion_matrix(df_holdout["classe"], y_pred).tolist(),
    }

    CAMINHO_MODELO.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, CAMINHO_MODELO)

    return metricas


def carregar_modelo() -> Pipeline:
    """Carrega o pipeline já treinado a partir do disco."""
    if not CAMINHO_MODELO.exists():
        raise FileNotFoundError(
            f"Modelo não encontrado em {CAMINHO_MODELO}. Rode o treinamento primeiro: python classifier.py"
        )
    return joblib.load(CAMINHO_MODELO)


def _obter_vocabulario_invertido(tfidf: TfidfVectorizer) -> dict[int, str]:
    """Cacheia o mapeamento índice -> termo no próprio vetorizador."""
    cache = getattr(tfidf, "_vocab_invertido_cache", None)
    if cache is None:
        cache = {indice: termo for termo, indice in tfidf.vocabulary_.items()}
        setattr(tfidf, "_vocab_invertido_cache", cache)
    return cache


def prever_sentimento(pipeline: Pipeline, textos: list[str]) -> list[dict]:
    """
    Prevê o sentimento de uma lista de textos em uma única passagem pelo TF-IDF.

    Além da classe binária (positivo/negativo), devolvemos a probabilidade
    da classe positiva. Isso permite a quem consome essa função classificar
    em 3 faixas (positivo/neutro/negativo) olhando o quão confiante o modelo
    ficou, em vez de forçar tudo em só duas categorias.
    """
    if not textos:
        return []

    textos_limpos = [limpar_tweet(str(t)) for t in textos]
    probabilidades = pipeline.predict_proba(textos_limpos)

    # índice da classe positiva (1) dentro do array de probabilidades
    indice_classe_positiva = list(pipeline.classes_).index(1)

    resultados = []
    for proba in probabilidades:
        prob_pos = float(proba[indice_classe_positiva])
        resultados.append({
            "sentimento": "positivo" if prob_pos >= 0.5 else "negativo",
            "confianca": float(max(proba)),
            "probabilidade_positiva": prob_pos,
        })
    return resultados


def explicar_sentimento(pipeline: Pipeline, texto: str, top_k: int = 4) -> list[dict]:
    """
    Calcula as contribuições lineares (TF-IDF * peso da Regressão Logística)
    dos termos mais influentes na predição de um texto.
    """
    if not texto or top_k <= 0 or not hasattr(pipeline, "named_steps"):
        return []

    tfidf = pipeline.named_steps.get("tfidf")
    classificador = pipeline.named_steps.get("classifier")
    if tfidf is None or classificador is None or not hasattr(classificador, "coef_"):
        return []

    texto_limpo = limpar_tweet(str(texto))
    if not texto_limpo:
        return []

    matriz = tfidf.transform([texto_limpo]).tocoo()
    if matriz.nnz == 0:
        return []

    vocab_invertido = _obter_vocabulario_invertido(tfidf)
    sinal_classe_pos = 1.0 if list(pipeline.classes_).index(1) == 1 else -1.0
    coefs = classificador.coef_[0]

    contribuicoes = []
    for col, valor_tfidf in zip(matriz.col, matriz.data):
        score = float(valor_tfidf * coefs[col] * sinal_classe_pos)
        if score == 0.0:
            continue
        termo = vocab_invertido.get(int(col))
        if termo is None:
            continue
        contribuicoes.append({
            "termo": termo,
            "peso": round(score, 3),
            "direcao": "positivo" if score > 0 else "negativo",
        })

    contribuicoes.sort(key=lambda item: abs(item["peso"]), reverse=True)
    return contribuicoes[:top_k]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Treina o classificador de sentimentos do Sentiment140.")
    parser.add_argument(
        "--dataset", type=Path, default=CAMINHO_DATASET_PADRAO,
        help="Caminho do CSV do Sentiment140 (ou do arquivo de amostra pra teste rápido).",
    )
    parser.add_argument(
        "--amostra", type=int, default=None,
        help=(
            "Quantidade de linhas usadas do dataset antes do split 80/20 "
            "(padrão: usa o dataset inteiro). Use um valor baixo pra teste rápido, "
            "mas lembre que um pool de holdout pequeno rende menos tweets por tópico no app."
        ),
    )
    args = parser.parse_args()

    if not args.dataset.exists():
        print(f"Dataset não encontrado em: {args.dataset}")
        print("Baixe o Sentiment140 no Kaggle e coloque o CSV em data/ (veja o README.md),")
        print("ou rode com --dataset data/amostra_teste.csv pra um teste rápido do pipeline.")
    else:
        print(f"Treinando o modelo com {args.dataset}...")
        metricas = treinar_modelo(args.dataset, tamanho_amostra=args.amostra)
        print("Treinamento concluído! Modelo salvo em:", CAMINHO_MODELO)
        for nome, valor in metricas.items():
            print(f"{nome}: {valor}")
