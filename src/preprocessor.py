"""
Pré-processamento de texto para os tweets do Sentiment140.

Aplica a limpeza de ruído típico de tweet (menções, links, hashtags, RT) e a
normalização de texto vistas em aula, antes de passar o texto pro TfidfVectorizer.
"""

import html
import re
import unicodedata

# faixa unicode dos acentos combinantes (mesma ideia usada na aula de tokenização)
PADRAO_ACENTOS = re.compile(u"[̀-ͯ]")

# palavras de negação que a gente trata de forma especial (ver aplicar_negacao).
# inclui a forma "padrão" (not, never, cannot) e as formas informais sem
# apóstrofo que aparecem direto em tweets (didnt, wont, cant...). as formas
# COM apóstrofo (don't, won't, can't...) nem precisam estar aqui, porque a
# gente já normaliza elas pra essa mesma grafia lá em limpar_tweet
PALAVRAS_NEGACAO = {
    "not", "never", "cannot",
    "dont", "doesnt", "didnt",
    "wont", "wouldnt", "couldnt", "shouldnt",
    "isnt", "arent", "wasnt", "werent",
    "havent", "hasnt", "hadnt",
    "cant",
}

# quantas palavras depois da negação a gente marca com "not_". uma frase como
# "did not deserve to win" tem o sentimento negativo espalhado por mais de
# uma palavra depois do "not", então só marcar a primeira ("not_deserve")
# perderia parte do contexto negado
ESCOPO_NEGACAO = 3

# negações de duas palavras (sem apóstrofo, tipo "did not"). o regex de
# contração lá em limpar_tweet só pega coisa com "n't" (uma palavra só), não
# pega essas. então a gente troca a frase inteira por "not" ANTES de separar
# em palavras -- daí ela cai direto no mesmo mecanismo de PALAVRAS_NEGACAO
FRASES_NEGACAO = [
    "did not", "does not", "will not", "would not", "could not", "should not",
    "is not", "are not", "was not", "were not",
    "have not", "has not", "had not",
    "can not",
]


def normalizar_frases_negacao(texto: str) -> str:
    """Troca negações de duas palavras (ex: "did not") por só "not"."""
    for frase in FRASES_NEGACAO:
        texto = re.sub(r"\b" + frase + r"\b", "not", texto)
    return texto


# palavras com sentimento negativo forte por si só, mesmo sem nenhuma negação
# por perto. a gente repete elas no texto (ver reforcar_sinais_negativos) pra
# aparecerem com mais frequência -- e frequência é literalmente o que o
# TF-IDF usa pra decidir o peso de uma palavra. é uma forma bem manual e
# simples de "dar um empurrão" nelas
PALAVRAS_NEGATIVAS_FORTES = {
    "overrated", "awful", "terrible", "horrible", "disgusting", "worst",
    "hate", "boring", "disappointing", "useless", "annoying", "pathetic",
}


def reforcar_sinais_negativos(texto: str) -> str:
    """Duplica palavras negativas fortes pra elas pesarem mais no TF-IDF (mais frequência = mais peso)."""
    palavras = texto.split()
    extras = [palavra for palavra in palavras if palavra in PALAVRAS_NEGATIVAS_FORTES]
    if extras:
        texto = texto + " " + " ".join(extras)
    return texto


def aplicar_negacao(texto: str) -> str:
    """
    Marca as próximas palavras depois de uma negação com o prefixo "not_".

    Ex: "not very good" vira "not_very not_good" (com ESCOPO_NEGACAO = 3,
    pega até 3 palavras). Fazemos isso porque, pro TF-IDF, "good" sozinho é
    só uma feature positiva -- ele não "sabe" que teve um "not" antes
    invertendo o sentido. Juntando numa palavra só, o modelo aprende
    "not_good" como uma feature diferente de "good", com peso próprio (e
    provavelmente negativo).

    É uma regra simples baseada em janela de palavras, não entende a
    estrutura da frase, mas já ajuda bastante em casos comuns.
    """
    palavras = texto.split()
    resultado = []

    i = 0
    while i < len(palavras):
        palavra_atual = palavras[i]

        if palavra_atual in PALAVRAS_NEGACAO:
            # a palavra de negação em si não entra no resultado, só marca
            # as palavras seguintes dentro do escopo
            fim_escopo = min(i + 1 + ESCOPO_NEGACAO, len(palavras))
            for palavra_negada in palavras[i + 1:fim_escopo]:
                resultado.append("not_" + palavra_negada)
            i = fim_escopo
        else:
            resultado.append(palavra_atual)
            i += 1

    return " ".join(resultado)


def limpar_tweet(texto: str) -> str:
    """Remove ruído específico de tweet e normaliza o texto."""

    # o tweets_pool.csv tem entidades HTML tipo &amp; &quot; &lt; que vieram
    # direto do dataset original sem serem decodificadas. precisa ser a
    # primeira coisa, antes de qualquer outra limpeza, senão essas entidades
    # viram lixo (ex: "&amp;" sendo quebrado pelo resto do pré-processamento)
    texto = html.unescape(texto)

    texto = texto.lower()

    # troca negações de duas palavras ("did not", "is not"...) por "not",
    # antes de mexer em mais nada
    texto = normalizar_frases_negacao(texto)

    # normaliza QUALQUER contração com "n't" (don't, doesn't, didn't, won't,
    # can't, wouldn't...) pra grafia sem apóstrofo. isso importa porque lá na
    # frente a gente troca pontuação por ESPAÇO (não remove), então "don't"
    # viraria "don t" (duas palavras) em vez de "dont" -- e "dont" é o que
    # está na lista de negações
    texto = re.sub(r"\b(\w+)n't\b", r"\1nt", texto)

    # remove links (http, https, www)
    texto = re.sub(r"http\S+|www\.\S+", " ", texto)

    # remove menções (@usuario) e o marcador de retweet "rt"
    texto = re.sub(r"@\w+", " ", texto)
    texto = re.sub(r"\brt\b", " ", texto)

    # tira o "#" mas mantém a palavra da hashtag, já que ela carrega sentimento
    texto = re.sub(r"#(\w+)", r"\1", texto)

    # normaliza acentuação/unicode, igual fizemos na aula de tokenização
    texto = unicodedata.normalize("NFD", texto)
    texto = PADRAO_ACENTOS.sub("", texto)

    # substitui tudo que não é letra, número ou espaço por espaço
    # (isso já remove os apóstrofos, por isso "dont"/"doesnt" aparecem colados)
    texto = re.sub(r"[^\w\s]", " ", texto)

    # colapsa espaços múltiplos
    texto = re.sub(r"\s+", " ", texto).strip()

    # reforça sinais negativos fortes ANTES da negação, pra duplicar a
    # palavra original (ex: "terrible") antes que a negação por perto
    # troque alguma coisa de nome
    texto = reforcar_sinais_negativos(texto)

    # trata negação por último, já com o texto limpo e em palavras separadas
    texto = aplicar_negacao(texto)

    return texto


def tokenizar(texto: str) -> list[str]:
    """Tokenização simples por espaço, igual vimos na aula de tokenização."""
    return texto.split()
