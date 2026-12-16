"""
Servidor Flask do simulador de análise de sentimentos estilo Twitter/X.

Toda a parte de PLN (limpeza, TF-IDF, Regressão Logística) continua em
classifier.py/preprocessor.py. Esse arquivo só cuida de servir a interface
e expor os dados (tópicos, tweets, classificação) como JSON pro JavaScript
do front consumir.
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

import hashlib
import os
import random
import re
import threading
from pathlib import Path

import numpy as np
import pandas as pd
from flask import Flask, jsonify, render_template, request, session

try:
    from classifier import carregar_modelo, explicar_sentimento, prever_sentimento
except ImportError:  # pragma: no cover - suporte a `python -m src.*`
    from src.classifier import carregar_modelo, explicar_sentimento, prever_sentimento

# Garante o limite mesmo se NumPy/OpenBLAS tiver sido pré-carregado.
limitar_bibliotecas_ja_carregadas()

RAIZ_PROJETO = Path(__file__).resolve().parent.parent
CAMINHO_POOL_TWEETS = RAIZ_PROJETO / "data" / "tweets_pool.csv"

QTD_TOPICOS_EXIBIDOS = 8
QTD_TWEETS_POR_TOPICO = 20
QTD_TWEETS_ANALISADOS_TOPICO = 200
MAX_CHARS_CLASSIFY = 500

# limites de probabilidade pra decidir se um tweet é positivo, neutro ou
# negativo. o modelo é binário, então "neutro" aqui é quando o modelo ficou
# em cima do muro (probabilidade da classe positiva perto de 50%)
LIMITE_POSITIVO = 0.6
LIMITE_NEGATIVO = 0.4

# pool de 25 tópicos plausíveis pra 2009 (ano dos tweets do Sentiment140),
# cada um com as palavras-chave usadas pra filtrar tweets reais do holdout
TOPICOS_POOL = {
    "Michael Jackson": {"categoria": "Música", "palavras_chave": ["michael jackson", "thriller", "king of pop", "moonwalk"]},
    "Lady Gaga": {"categoria": "Música", "palavras_chave": ["lady gaga", "gaga", "poker face", "just dance"]},
    "Taylor Swift": {"categoria": "Música", "palavras_chave": ["taylor swift", "tswift", "fearless"]},
    "Kanye West": {"categoria": "Música", "palavras_chave": ["kanye west", "kanye"]},
    "VMAs": {"categoria": "Entretenimento", "palavras_chave": ["vma", "vmas", "video music awards", "mtv awards"]},
    "Grammys": {"categoria": "Música", "palavras_chave": ["grammy", "grammys", "grammy awards"]},
    "Twilight": {"categoria": "Entretenimento", "palavras_chave": ["twilight", "edward cullen", "bella swan", "new moon", "jacob black"]},
    "Harry Potter": {"categoria": "Entretenimento", "palavras_chave": ["harry potter", "hogwarts", "half blood prince", "hermione"]},
    "iPhone": {"categoria": "Tecnologia", "palavras_chave": ["iphone", "ipod", "ios", "app store", "steve jobs", "macbook"]},
    "Twitter": {"categoria": "Tecnologia", "palavras_chave": ["twitter", "tweet", "tweeting", "tweetdeck"]},
    "Facebook": {"categoria": "Tecnologia", "palavras_chave": ["facebook", "newsfeed", "fb"]},
    "Windows 7": {"categoria": "Tecnologia", "palavras_chave": ["windows 7", "win7", "windows vista", "microsoft"]},
    "Google": {"categoria": "Tecnologia", "palavras_chave": ["google", "gmail", "google search", "android"]},
    "Football": {"categoria": "Esportes", "palavras_chave": ["football", "nfl", "touchdown", "quarterback"]},
    "NBA": {"categoria": "Esportes", "palavras_chave": ["nba", "basketball", "lebron", "kobe"]},
    "Baseball": {"categoria": "Esportes", "palavras_chave": ["baseball", "mlb", "home run", "yankees"]},
    "Soccer": {"categoria": "Esportes", "palavras_chave": ["soccer", "world cup", "fifa", "premier league", "champions league"]},
    "Obama": {"categoria": "Política", "palavras_chave": ["obama", "barack obama", "white house", "inauguration"]},
    "Economy": {"categoria": "Economia", "palavras_chave": ["economy", "recession", "unemployment", "jobless"]},
    "Stock Market": {"categoria": "Negócios", "palavras_chave": ["stock market", "stocks", "dow jones", "nasdaq", "wall street"]},
    "Starbucks": {"categoria": "Estilo de vida", "palavras_chave": ["starbucks", "frappuccino", "latte"]},
    "Netflix": {"categoria": "Estilo de vida", "palavras_chave": ["netflix", "dvd queue", "streaming"]},
    "Amazon": {"categoria": "Estilo de vida", "palavras_chave": ["amazon", "kindle", "amazon.com"]},
    "Monday": {"categoria": "Estilo de vida", "palavras_chave": ["monday", "mondays", "case of the mondays"]},
    "Summer": {"categoria": "Estilo de vida", "palavras_chave": ["summer", "summertime", "summer vacation"]},
}

# pré-compila um regex único por tópico (uma alternância de todas as palavras-chave,
# com borda de palavra) pra poder filtrar o pool inteiro de uma vez com str.contains
# vetorizado, em vez de rodar regex linha a linha em python puro (isso era o gargalo
# que deixava a home lentíssima com um pool de 320 mil tweets)
for _topico in TOPICOS_POOL.values():
    _alternativas = "|".join(re.escape(p.lower()) for p in _topico["palavras_chave"])
    _topico["padrao_compilado"] = re.compile(
        r"\b(?:" + _alternativas + r")\b",
        flags=re.IGNORECASE,
    )

app = Flask(__name__)
# chave só pra assinar o cookie de sessão (guarda quais tópicos estão em
# alta e as seeds de amostragem); não guarda nada sensível
app.secret_key = os.environ.get("FLASK_SECRET_KEY") or os.urandom(24)

_lock = threading.Lock()
_pipeline = None
_df_pool = None
_indices_topicos = None
_indices_pool_id = None


def obter_pipeline():
    global _pipeline
    if _pipeline is None:
        with _lock:
            if _pipeline is None:
                _pipeline = carregar_modelo()
    return _pipeline


def obter_pool():
    global _df_pool
    if _df_pool is None:
        with _lock:
            if _df_pool is None:
                if not CAMINHO_POOL_TWEETS.exists():
                    df = pd.DataFrame(columns=["user", "text", "sentiment_label"])
                else:
                    df = pd.read_csv(CAMINHO_POOL_TWEETS)
                df["text"] = df["text"].fillna("").astype(str)
                if "user" in df.columns:
                    df["user"] = df["user"].fillna("usuario").astype(str)
                _df_pool = df
    return _df_pool


def obter_indices_topicos() -> dict[str, np.ndarray]:
    """Pré-indexa os índices de linha de cada tópico sobre o pool em memória."""
    global _indices_topicos, _indices_pool_id
    df_pool = obter_pool()
    pool_id = id(df_pool)
    if _indices_topicos is None or _indices_pool_id != pool_id:
        with _lock:
            df_pool = obter_pool()
            pool_id = id(df_pool)
            if _indices_topicos is None or _indices_pool_id != pool_id:
                textos = df_pool["text"].fillna("").astype(str)
                indices = {}
                for nome, dados in TOPICOS_POOL.items():
                    mascara = textos.str.contains(dados["padrao_compilado"], regex=True, na=False)
                    indices[nome] = np.flatnonzero(mascara.to_numpy())
                _indices_topicos = indices
                _indices_pool_id = pool_id
    return _indices_topicos


def filtrar_tweets_do_topico(nome_topico: str) -> pd.DataFrame:
    """Filtra o pool pelas palavras-chave do tópico usando índice pré-computado."""
    indices = obter_indices_topicos()[nome_topico]
    return obter_pool().iloc[indices]


def classificar_com_faixas(textos: list[str]) -> list[dict]:
    """Classifica em tempo real e já separa em positivo/neutro/negativo pela probabilidade."""
    if not textos:
        return []
    pipeline = obter_pipeline()
    previsoes = prever_sentimento(pipeline, textos)
    for previsao in previsoes:
        p = previsao["probabilidade_positiva"]
        if p >= LIMITE_POSITIVO:
            previsao["faixa"] = "positivo"
        elif p <= LIMITE_NEGATIVO:
            previsao["faixa"] = "negativo"
        else:
            previsao["faixa"] = "neutro"
    return previsoes


def media_confianca_da_faixa(previsoes: list[dict], faixa: str) -> float:
    """Confiança média (0 a 1) das previsões de uma faixa específica. Usado no tooltip do badge."""
    confiancas = [p["confianca"] for p in previsoes if p["faixa"] == faixa]
    if not confiancas:
        return 0.0
    return round(sum(confiancas) / len(confiancas), 3)


# peso de cada faixa pro índice de sentimento ponderado
PESO_FAIXA = {"positivo": 1, "neutro": 0, "negativo": -1}

# O intervalo de -5 a +5 representa neutralidade. Fora dessa faixa, o sinal
# do índice define diretamente a classificação geral do tópico.
LIMITE_GERAL_NEUTRO = 5.0

CORES_SENTIMENTO_GERAL = {
    "positivo": "#00BA7C",
    "negativo": "#F4212E",
    "neutro": "#FFD400",
}


def calcular_indice_sentimento(previsoes: list[dict]) -> float:
    """
    Calcula um índice de sentimento contínuo de -100 a +100 para o conjunto de tweets.

    Quando `probabilidade_positiva` está disponível, usa a polaridade esperada
    contínua `(2 * p - 1)` — evitando o degrau artificial na fronteira da faixa
    neutra (`p = 0.4` / `0.6`) e preservando a mesma escala fixa de -100 a +100.
    """
    if not previsoes:
        return 0.0

    soma_polaridades = 0.0
    for p in previsoes:
        if "probabilidade_positiva" in p and p["probabilidade_positiva"] is not None:
            soma_polaridades += 2.0 * float(p["probabilidade_positiva"]) - 1.0
        else:
            soma_polaridades += float(p["confianca"]) * PESO_FAIXA[p["faixa"]]

    media = soma_polaridades / len(previsoes)
    return round(media * 100, 1)


def classificar_sentimento_geral(percentuais: dict, indice_ponderado: float) -> dict:
    """
    Classifica o sentimento agregado de um tópico usando somente o índice
    ponderado como regra de decisão. As porcentagens entram apenas no texto
    explicativo do badge e nunca mudam a classe calculada pelo índice.

    Esta função é a fonte única da verdade para o badge, as bolinhas dos
    tópicos e o valor/cor do medidor. Assim, um índice -21,5 sempre será
    negativo em todos os componentes, mesmo quando a contagem negativa for
    exatamente 50%.
    """
    try:
        indice = float(indice_ponderado)
    except (TypeError, ValueError) as erro:
        raise ValueError("O índice ponderado deve ser um número.") from erro

    # Protege o gauge de valores inválidos, mesmo que outra implementação do
    # cálculo do índice seja introduzida no futuro.
    indice = round(max(-100.0, min(100.0, indice)), 1)

    percentual_positivo = float(percentuais.get("positivo", 0.0))
    percentual_neutro = float(percentuais.get("neutro", 0.0))
    percentual_negativo = float(percentuais.get("negativo", 0.0))
    sinal = "+" if indice > 0 else ""

    if indice > LIMITE_GERAL_NEUTRO:
        tipo = "positivo"
        classe = "Positivo"
        texto_badge = (
            f"Este tópico apresenta sentimento geral positivo — índice ponderado "
            f"{sinal}{indice:.1f} ({percentual_positivo:.1f}% de tweets positivos)"
        )
    elif indice < -LIMITE_GERAL_NEUTRO:
        tipo = "negativo"
        classe = "Negativo"
        texto_badge = (
            f"Este tópico apresenta sentimento geral negativo — índice ponderado "
            f"{indice:.1f} ({percentual_negativo:.1f}% de tweets negativos)"
        )
    else:
        tipo = "neutro"
        classe = "Neutro"
        texto_badge = (
            f"Este tópico apresenta sentimento geral neutro — índice ponderado "
            f"{sinal}{indice:.1f} ({percentual_neutro:.1f}% de tweets neutros)"
        )

    return {
        "classe": classe,
        "tipo": tipo,
        "texto_badge": texto_badge,
        "cor": CORES_SENTIMENTO_GERAL[tipo],
        "valor_medidor": indice,
    }


def resumir_faixas(previsoes: list[dict]) -> dict:
    total = len(previsoes) or 1
    positivos = sum(1 for p in previsoes if p["faixa"] == "positivo")
    neutros = sum(1 for p in previsoes if p["faixa"] == "neutro")
    negativos = sum(1 for p in previsoes if p["faixa"] == "negativo")

    percentuais = {
        "positivo": round(100 * positivos / total, 1),
        "neutro": round(100 * neutros / total, 1),
        "negativo": round(100 * negativos / total, 1),
    }
    indice_sentimento = calcular_indice_sentimento(previsoes)
    sentimento_geral = classificar_sentimento_geral(percentuais, indice_sentimento)

    return {
        "positivos": positivos,
        "neutros": neutros,
        "negativos": negativos,
        "total_analisado": len(previsoes),
        "amostra_pequena": len(previsoes) < 30,
        "percentual_positivo": percentuais["positivo"],
        "percentual_neutro": percentuais["neutro"],
        "percentual_negativo": percentuais["negativo"],
        "indice_sentimento": indice_sentimento,
        "sentimento_geral": sentimento_geral,
        # confiança média por faixa, usada no tooltip do badge de cada tweet
        # (mostra por que o índice pode "parecer" diferente de uma simples
        # contagem de tweets positivos/negativos)
        "confianca_media_positivo": media_confianca_da_faixa(previsoes, "positivo"),
        "confianca_media_neutro": media_confianca_da_faixa(previsoes, "neutro"),
        "confianca_media_negativo": media_confianca_da_faixa(previsoes, "negativo"),
    }


def numero_pseudo_aleatorio(texto: str, maximo: int) -> int:
    """Gera um número 'estável' a partir do hash do texto, só pra curtidas/RTs simulados."""
    digest = hashlib.md5(texto.encode("utf-8")).hexdigest()
    return int(digest, 16) % maximo


TEMPOS_RELATIVOS = ["1h", "2h", "3h", "4h", "5h", "6h", "8h", "12h", "1d", "2d"]


def _amostrar_topico(nome_topico: str, seed: int) -> tuple[pd.DataFrame, int]:
    """Retorna amostra determinística de até QTD_TWEETS_ANALISADOS_TOPICO e o total no pool."""
    df_filtrado = filtrar_tweets_do_topico(nome_topico)
    total_pool = len(df_filtrado)
    qtd_analise = min(QTD_TWEETS_ANALISADOS_TOPICO, total_pool)
    amostra = df_filtrado.sample(n=qtd_analise, random_state=seed) if qtd_analise else df_filtrado
    return amostra, total_pool


def montar_resumo_topico(nome_topico: str, seed: int) -> dict:
    """Monta o card resumido de um tópico (usado na Em Alta e no /refresh)."""
    amostra, total_pool = _amostrar_topico(nome_topico, seed)

    previsoes = classificar_com_faixas(amostra["text"].tolist())
    resumo = resumir_faixas(previsoes)

    return {
        "nome": nome_topico,
        "categoria": TOPICOS_POOL[nome_topico]["categoria"],
        "quantidade_pool": int(total_pool),
        "quantidade_analisada": int(len(previsoes)),
        **resumo,
    }


def sortear_topicos_ativos() -> dict:
    """Escolhe 8 tópicos aleatórios do pool e gera uma seed de amostragem pra cada um."""
    nomes = random.sample(list(TOPICOS_POOL.keys()), QTD_TOPICOS_EXIBIDOS)
    return {nome: random.randint(0, 1_000_000) for nome in nomes}


def garantir_topicos_na_sessao() -> dict:
    seeds = session.get("seeds_topicos")
    valido = (
        isinstance(seeds, dict)
        and len(seeds) > 0
        and all(
            nome in TOPICOS_POOL and isinstance(seed, int) and not isinstance(seed, bool)
            for nome, seed in seeds.items()
        )
    )
    if not valido:
        seeds = sortear_topicos_ativos()
        session["seeds_topicos"] = seeds
    return seeds


# ---------------------------------------------------------------------------
# Rotas de página
# ---------------------------------------------------------------------------

@app.route("/")
def pagina_inicial():
    seeds = garantir_topicos_na_sessao()
    topicos = [montar_resumo_topico(nome, seed) for nome, seed in seeds.items()]
    return render_template("index.html", aba_inicial="emalta", topicos_iniciais=topicos)


@app.route("/paravoce")
def pagina_para_voce():
    seeds = garantir_topicos_na_sessao()
    topicos = [montar_resumo_topico(nome, seed) for nome, seed in seeds.items()]
    return render_template("index.html", aba_inicial="paravoce", topicos_iniciais=topicos)


# ---------------------------------------------------------------------------
# Rotas de API
# ---------------------------------------------------------------------------

@app.route("/refresh", methods=["POST"])
def atualizar_topicos():
    seeds = sortear_topicos_ativos()
    session["seeds_topicos"] = seeds
    topicos = [montar_resumo_topico(nome, seed) for nome, seed in seeds.items()]
    return jsonify({"topicos": topicos})


@app.route("/topic/<nome_topico>")
def detalhe_topico(nome_topico):
    if nome_topico not in TOPICOS_POOL:
        return jsonify({"erro": "Tópico não encontrado"}), 404

    seeds = garantir_topicos_na_sessao()
    seed = seeds.get(nome_topico, random.randint(0, 1_000_000))

    amostra, total_pool = _amostrar_topico(nome_topico, seed)

    textos_analise = amostra["text"].tolist()
    previsoes_analise = classificar_com_faixas(textos_analise)
    resumo = resumir_faixas(previsoes_analise)

    amostra_exibicao = amostra.iloc[:QTD_TWEETS_POR_TOPICO]
    textos_exibicao = amostra_exibicao["text"].tolist()
    usuarios_exibicao = (
        amostra_exibicao["user"].astype(str).tolist()
        if "user" in amostra_exibicao.columns
        else ["usuario"] * len(textos_exibicao)
    )
    previsoes_exibicao = previsoes_analise[:QTD_TWEETS_POR_TOPICO]
    pipeline = obter_pipeline() if textos_exibicao else None

    tweets = []
    for texto, usuario, previsao in zip(textos_exibicao, usuarios_exibicao, previsoes_exibicao):
        tweets.append({
            "handle": f"@{usuario}",
            "nome_exibicao": usuario.capitalize(),
            "iniciais": usuario[:2].upper(),
            "texto": texto,
            "faixa": previsao["faixa"],
            "confianca": previsao["confianca"],
            "probabilidade_positiva": previsao["probabilidade_positiva"],
            "explicacao": explicar_sentimento(pipeline, texto, top_k=4),
            "curtidas": numero_pseudo_aleatorio(texto + "curtidas", 480) + 1,
            "retweets": numero_pseudo_aleatorio(texto + "retweets", 90) + 1,
            "tempo": TEMPOS_RELATIVOS[numero_pseudo_aleatorio(texto + "tempo", len(TEMPOS_RELATIVOS))],
        })

    return jsonify({
        "nome": nome_topico,
        "categoria": TOPICOS_POOL[nome_topico]["categoria"],
        "quantidade_pool": int(total_pool),
        "quantidade_analisada": int(len(previsoes_analise)),
        "tweets": tweets,
        "resumo": resumo,
    })


@app.route("/classify", methods=["POST"])
def classificar_texto():
    dados = request.get_json(silent=True)
    if not isinstance(dados, dict) or not isinstance(dados.get("texto"), str):
        return jsonify({"erro": "Envie um campo 'texto' válido (string)."}), 400

    texto = dados["texto"].strip()
    if not texto:
        return jsonify({"erro": "Texto vazio"}), 400
    if len(texto) > MAX_CHARS_CLASSIFY:
        return jsonify({"erro": f"Texto excede o limite de {MAX_CHARS_CLASSIFY} caracteres."}), 400

    previsao = classificar_com_faixas([texto])[0]
    explicacao = explicar_sentimento(obter_pipeline(), texto, top_k=4)
    return jsonify({
        "faixa": previsao["faixa"],
        "confianca": previsao["confianca"],
        "probabilidade_positiva": previsao["probabilidade_positiva"],
        "explicacao": explicacao,
    })


if __name__ == "__main__":
    # O reloader do Flask cria um segundo processo e duplica o consumo de
    # memória. Para o uso normal do projeto, iniciamos sem debug/reloader.
    # Quando necessário, o debug pode ser ativado com FLASK_DEBUG=1.
    modo_debug = os.environ.get("FLASK_DEBUG", "0") == "1"
    app.run(debug=modo_debug, port=5000, use_reloader=False)
