"""
Script de avaliação do modelo já treinado, pensado pra gerar os números e
exemplos que vão pro relatório (seção de Resultados e Discussão).

Roda o modelo contra uma amostra do pool de holdout -- tweets reais que o
modelo NUNCA viu durante o treino -- e imprime tudo direto no terminal, de
forma colorida, usando a biblioteca rich.

Rodar com: python src/avaliar_modelo.py
"""

from runtime_config import (
    configurar_bibliotecas_numericas,
    limitar_bibliotecas_ja_carregadas,
)

# Precisa executar antes de importar Pandas, NumPy, SciPy ou Scikit-learn.
configurar_bibliotecas_numericas()

import random
from pathlib import Path

import pandas as pd
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.text import Text
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from classifier import carregar_modelo, prever_sentimento

# Garante o limite mesmo se NumPy/OpenBLAS tiver sido pré-carregado.
limitar_bibliotecas_ja_carregadas()

RAIZ_PROJETO = Path(__file__).resolve().parent.parent
CAMINHO_POOL_TWEETS = RAIZ_PROJETO / "data" / "tweets_pool.csv"

TAMANHO_AMOSTRA = 500
QTD_EXEMPLOS = 5

console = Console()


def carregar_amostra_avaliacao() -> pd.DataFrame:
    """Sorteia TAMANHO_AMOSTRA tweets do pool de holdout."""
    if not CAMINHO_POOL_TWEETS.exists():
        raise FileNotFoundError(
            f"Pool não encontrado em {CAMINHO_POOL_TWEETS}. Rode o treinamento primeiro: python classifier.py"
        )

    df_pool = pd.read_csv(CAMINHO_POOL_TWEETS)
    qtd = min(TAMANHO_AMOSTRA, len(df_pool))
    # SEM random_state fixo de propósito: a ideia é que cada execução sorteie
    # uma amostra diferente do pool, pra mostrar que o modelo generaliza (e
    # não decorou) tweets diferentes a cada rodada -- por isso os números
    # variam um pouco de execução pra execução. Isso é intencional, não é bug
    return df_pool.sample(n=qtd)


def avaliar():
    pipeline = carregar_modelo()
    df_amostra = carregar_amostra_avaliacao()

    textos = df_amostra["text"].astype(str).tolist()

    # o sentiment_label do pool é o rótulo ORIGINAL do Sentiment140 (tirado
    # do emoticon do tweet, lá em 2009). aqui a gente usa ele só pra avaliar
    # o modelo -- bem diferente do app, que nunca olha esse rótulo, já que
    # lá o objetivo é simular classificação em tempo real, não avaliação
    rotulos_verdadeiros = (df_amostra["sentiment_label"] == "positive").astype(int).tolist()

    previsoes = prever_sentimento(pipeline, textos)
    rotulos_preditos = [1 if p["sentimento"] == "positivo" else 0 for p in previsoes]

    metricas = {
        "Acurácia": accuracy_score(rotulos_verdadeiros, rotulos_preditos),
        "Precisão": precision_score(rotulos_verdadeiros, rotulos_preditos),
        "Recall": recall_score(rotulos_verdadeiros, rotulos_preditos),
        "F1-score": f1_score(rotulos_verdadeiros, rotulos_preditos),
    }
    matriz = confusion_matrix(rotulos_verdadeiros, rotulos_preditos)

    exibir_cabecalho(len(textos))
    exibir_metricas(metricas)
    exibir_matriz_confusao(matriz)

    exemplos_corretos, exemplos_errados = selecionar_exemplos(textos, rotulos_verdadeiros, rotulos_preditos, previsoes)
    exibir_exemplos("5 Exemplos Corretos", exemplos_corretos, correto=True)
    exibir_exemplos("5 Exemplos Incorretos", exemplos_errados, correto=False)

    exibir_explicacao_didatica()


# ---------------------------------------------------------------------------
# seleção de exemplos
# ---------------------------------------------------------------------------

def selecionar_exemplos(textos, rotulos_verdadeiros, rotulos_preditos, previsoes):
    """Sorteia QTD_EXEMPLOS acertos e QTD_EXEMPLOS erros, com texto, rótulos e confiança."""
    indices_certos = [i for i in range(len(textos)) if rotulos_preditos[i] == rotulos_verdadeiros[i]]
    indices_errados = [i for i in range(len(textos)) if rotulos_preditos[i] != rotulos_verdadeiros[i]]

    amostra_certos = random.sample(indices_certos, min(QTD_EXEMPLOS, len(indices_certos)))
    amostra_errados = random.sample(indices_errados, min(QTD_EXEMPLOS, len(indices_errados)))

    def montar_exemplo(i):
        return {
            "texto": textos[i],
            "previsto": previsoes[i]["sentimento"],
            "real": "positivo" if rotulos_verdadeiros[i] == 1 else "negativo",
            "confianca": previsoes[i]["confianca"],
        }

    exemplos_corretos = [montar_exemplo(i) for i in amostra_certos]
    exemplos_errados = [montar_exemplo(i) for i in amostra_errados]
    return exemplos_corretos, exemplos_errados


# ---------------------------------------------------------------------------
# exibição no terminal (rich)
# ---------------------------------------------------------------------------

def exibir_cabecalho(tamanho_amostra: int):
    texto = Text()
    texto.append("Regressão Logística + TF-IDF, treinado no Sentiment140\n", style="bold white")
    texto.append(f"Avaliado em {tamanho_amostra} tweets sorteados do pool de holdout (nunca vistos no treino)\n\n", style="white")
    texto.append(
        "Nota: a amostra é sorteada aleatoriamente a cada execução (sem seed fixa), "
        "então os números variam um pouco de uma rodada pra outra. Isso é intencional: "
        "mostra que o modelo generaliza bem pra tweets diferentes, não que decorou uma amostra específica.",
        style="dim italic",
    )
    console.print(Panel(texto, title="Relatório de Avaliação do Modelo", border_style="cyan"))


def cor_metrica(valor: float) -> str:
    """Verde acima de 80%, amarelo entre 70-80%, vermelho abaixo de 70%."""
    if valor > 0.80:
        return "green"
    if valor >= 0.70:
        return "yellow"
    return "red"


def exibir_metricas(metricas: dict):
    tabela = Table(title="Métricas", show_header=True, header_style="bold")
    tabela.add_column("Métrica")
    tabela.add_column("Valor", justify="right")

    for nome, valor in metricas.items():
        cor = cor_metrica(valor)
        tabela.add_row(nome, Text(f"{valor:.1%}", style=f"bold {cor}"))

    console.print(tabela)


def exibir_matriz_confusao(matriz):
    negativo_negativo, positivo_negativo = matriz[0]
    negativo_positivo, positivo_positivo = matriz[1]

    tabela = Table(title="Matriz de Confusão", show_header=True, header_style="bold")
    tabela.add_column("")
    tabela.add_column("Previsto: negativo", justify="center")
    tabela.add_column("Previsto: positivo", justify="center")

    tabela.add_row(
        "Real: negativo",
        Text(str(negativo_negativo), style="bold green"),
        Text(str(positivo_negativo), style="bold red"),
    )
    tabela.add_row(
        "Real: positivo",
        Text(str(negativo_positivo), style="bold red"),
        Text(str(positivo_positivo), style="bold green"),
    )

    console.print(tabela)


def exibir_exemplos(titulo: str, exemplos: list[dict], correto: bool):
    cor = "green" if correto else "red"
    tabela = Table(title=titulo, show_header=True, header_style="bold", border_style=cor)
    tabela.add_column("Tweet", overflow="fold", max_width=60)
    tabela.add_column("Previsto")
    tabela.add_column("Real")
    tabela.add_column("Confiança", justify="right")

    for exemplo in exemplos:
        tabela.add_row(
            exemplo["texto"],
            Text(exemplo["previsto"], style=f"bold {cor}"),
            exemplo["real"],
            f"{exemplo['confianca']:.0%}",
        )

    console.print(tabela)


def exibir_explicacao_didatica():
    texto = Text()
    texto.append("Acurácia: ", style="bold")
    texto.append("de todos os tweets avaliados, quantos o modelo classificou corretamente. "
                  "É a métrica mais simples, mas pode enganar se as classes forem desbalanceadas.\n\n")

    texto.append("Precisão: ", style="bold")
    texto.append("dos tweets que o modelo disse serem positivos, quantos realmente eram positivos. "
                  "Precisão baixa significa muitos falsos positivos.\n\n")

    texto.append("Recall: ", style="bold")
    texto.append("dos tweets que realmente eram positivos, quantos o modelo conseguiu identificar. "
                  "Recall baixo significa que o modelo deixa passar muitos positivos.\n\n")

    texto.append("F1-score: ", style="bold")
    texto.append("uma média entre precisão e recall, útil pra resumir os dois numa métrica só.\n\n")

    texto.append("Matriz de confusão: ", style="bold")
    texto.append("mostra exatamente onde o modelo acertou (diagonal, em verde) e onde errou "
                  "(fora da diagonal, em vermelho), separando os erros por tipo.")

    console.print(Panel(texto, title="O que cada métrica significa", border_style="cyan"))


if __name__ == "__main__":
    avaliar()
