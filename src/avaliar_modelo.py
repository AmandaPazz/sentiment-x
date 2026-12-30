"""
Script de avaliação do modelo já treinado, pensado pra gerar os números e
exemplos que vão pro relatório (seção de Resultados e Discussão).

Roda o modelo contra uma amostra do pool de holdout -- tweets reais que o
modelo NUNCA viu durante o treino -- e imprime tudo direto no terminal, de
forma colorida, usando a biblioteca rich.

Rodar com: python src/avaliar_modelo.py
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
import random
from pathlib import Path

import numpy as np
import pandas as pd
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.text import Text
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

try:
    from classifier import COLUNAS_SENTIMENT140, carregar_modelo, prever_sentimento
except ImportError:  # pragma: no cover - suporte a `python -m src.*`
    from src.classifier import COLUNAS_SENTIMENT140, carregar_modelo, prever_sentimento

# Garante o limite mesmo se NumPy/OpenBLAS tiver sido pré-carregado.
limitar_bibliotecas_ja_carregadas()

RAIZ_PROJETO = Path(__file__).resolve().parent.parent
CAMINHO_POOL_TWEETS = RAIZ_PROJETO / "data" / "tweets_pool.csv"

TAMANHO_AMOSTRA = 500
QTD_EXEMPLOS = 5

console = Console()


def carregar_amostra_avaliacao(
    tamanho_amostra: int = TAMANHO_AMOSTRA,
    seed: int | None = None,
    completo: bool = False,
) -> pd.DataFrame:
    """Sorteia uma amostra (ou carrega todo o holdout quando completo=True)."""
    if not CAMINHO_POOL_TWEETS.exists():
        raise FileNotFoundError(
            f"Pool não encontrado em {CAMINHO_POOL_TWEETS}. Rode o treinamento primeiro: python src/classifier.py"
        )

    df_pool = pd.read_csv(CAMINHO_POOL_TWEETS)
    if completo or tamanho_amostra >= len(df_pool):
        return df_pool
    return df_pool.sample(n=max(1, tamanho_amostra), random_state=seed)


def calcular_ece(y_true, probs, n_bins: int = 10) -> float:
    """Calcula o Expected Calibration Error (ECE) em n_bins uniformes sobre [0, 1]."""
    y_arr = np.asarray(y_true, dtype=float)
    p_arr = np.asarray(probs, dtype=float)
    if len(y_arr) == 0:
        return 0.0

    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for idx, (lo, hi) in enumerate(zip(bins[:-1], bins[1:])):
        if idx == n_bins - 1:
            mascara = (p_arr >= lo) & (p_arr <= hi)
        else:
            mascara = (p_arr >= lo) & (p_arr < hi)
        qtd = int(np.sum(mascara))
        if qtd > 0:
            ece += (qtd / len(p_arr)) * abs(float(np.mean(y_arr[mascara])) - float(np.mean(p_arr[mascara])))
    return float(ece)


def calcular_metricas_avaliacao(
    rotulos_verdadeiros: list[int],
    previsoes: list[dict],
    limite_negativo: float = 0.4,
    limite_positivo: float = 0.6,
) -> dict:
    """Calcula métricas clássicas, calibração probabilística e cobertura fora da faixa neutra."""
    y_true = np.asarray(rotulos_verdadeiros, dtype=int)
    probs = np.asarray([p["probabilidade_positiva"] for p in previsoes], dtype=float)
    y_pred = np.asarray([1 if p["sentimento"] == "positivo" else 0 for p in previsoes], dtype=int)

    classes_unicas = np.unique(y_true)
    roc_auc = float(roc_auc_score(y_true, probs)) if len(classes_unicas) >= 2 else None

    mascara_neutra = (probs > limite_negativo) & (probs < limite_positivo)
    taxa_neutra = float(np.mean(mascara_neutra)) if len(probs) else 0.0
    if np.any(~mascara_neutra):
        acuracia_seletiva = float(accuracy_score(y_true[~mascara_neutra], y_pred[~mascara_neutra]))
    else:
        acuracia_seletiva = 0.0

    return {
        "acuracia": float(accuracy_score(y_true, y_pred)),
        "precisao": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "roc_auc": roc_auc,
        "brier": float(brier_score_loss(y_true, probs)) if len(y_true) else 0.0,
        "ece": calcular_ece(y_true, probs),
        "taxa_neutra": taxa_neutra,
        "acuracia_seletiva": acuracia_seletiva,
        "matriz_confusao": confusion_matrix(y_true, y_pred, labels=[0, 1]),
    }


def avaliar(
    tamanho_amostra: int = TAMANHO_AMOSTRA,
    seed: int | None = None,
    completo: bool = False,
):
    pipeline = carregar_modelo()
    df_amostra = carregar_amostra_avaliacao(
        tamanho_amostra=tamanho_amostra,
        seed=seed,
        completo=completo,
    )

    textos = df_amostra["text"].fillna("").astype(str).tolist()

    # o sentiment_label do pool é o rótulo ORIGINAL do Sentiment140 (tirado
    # do emoticon do tweet, lá em 2009). aqui a gente usa ele só pra avaliar
    # o modelo -- bem diferente do app, que nunca olha esse rótulo, já que
    # lá o objetivo é simular classificação em tempo real, não avaliação
    rotulos_verdadeiros = (df_amostra["sentiment_label"] == "positive").astype(int).tolist()

    previsoes = prever_sentimento(pipeline, textos)
    rotulos_preditos = [1 if p["sentimento"] == "positivo" else 0 for p in previsoes]
    metricas = calcular_metricas_avaliacao(rotulos_verdadeiros, previsoes)

    metricas_principais = {
        "Acurácia": metricas["acuracia"],
        "Precisão": metricas["precisao"],
        "Recall": metricas["recall"],
        "F1-score": metricas["f1"],
        "Macro-F1": metricas["macro_f1"],
    }
    if metricas["roc_auc"] is not None:
        metricas_principais["ROC-AUC"] = metricas["roc_auc"]

    exibir_cabecalho(len(textos), seed=seed, completo=completo)
    exibir_metricas(metricas_principais)
    exibir_metricas_calibracao(metricas)
    exibir_matriz_confusao(metricas["matriz_confusao"])

    exemplos_corretos, exemplos_errados = selecionar_exemplos(
        textos, rotulos_verdadeiros, rotulos_preditos, previsoes, seed=seed
    )
    exibir_exemplos("5 Exemplos Corretos", exemplos_corretos, correto=True)
    exibir_exemplos("5 Exemplos Incorretos", exemplos_errados, correto=False)

    exibir_explicacao_didatica()


def avaliar_manual(caminho_manual: Path):
    """Avalia o modelo em um CSV manual de 3 classes (0=negativo, 2=neutro, 4=positivo)."""
    if not caminho_manual.exists():
        raise FileNotFoundError(f"Arquivo manual não encontrado em {caminho_manual}")

    pipeline = carregar_modelo()
    df = pd.read_csv(caminho_manual, encoding="latin-1", names=COLUNAS_SENTIMENT140, header=None)
    df = df[df["target"].isin([0, 2, 4])].copy()
    mapa = {0: "negativo", 2: "neutro", 4: "positivo"}
    y_true = [mapa[int(v)] for v in df["target"]]
    textos = df["text"].fillna("").astype(str).tolist()
    previsoes = prever_sentimento(pipeline, textos)

    y_pred = []
    for p in previsoes:
        prob = p["probabilidade_positiva"]
        if prob >= 0.6:
            y_pred.append("positivo")
        elif prob <= 0.4:
            y_pred.append("negativo")
        else:
            y_pred.append("neutro")

    labels = ["negativo", "neutro", "positivo"]
    acc = accuracy_score(y_true, y_pred)
    macro_f1 = f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)
    matriz = confusion_matrix(y_true, y_pred, labels=labels)

    console.print(Panel(f"Avaliação 3-classes em {len(textos)} tweets manuais ({caminho_manual.name})", title="Benchmark Manual 3-Classes", border_style="cyan"))
    exibir_metricas({"Acurácia (3 classes)": acc, "Macro-F1 (3 classes)": macro_f1})

    tabela = Table(title="Matriz de Confusão (3 classes)", show_header=True, header_style="bold")
    tabela.add_column("")
    for rot in labels:
        tabela.add_column(f"Prev: {rot}", justify="center")
    for idx, rot in enumerate(labels):
        tabela.add_row(f"Real: {rot}", *[str(matriz[idx][j]) for j in range(3)])
    console.print(tabela)


# ---------------------------------------------------------------------------
# seleção de exemplos
# ---------------------------------------------------------------------------

def selecionar_exemplos(textos, rotulos_verdadeiros, rotulos_preditos, previsoes, seed: int | None = None):
    """Sorteia QTD_EXEMPLOS acertos e QTD_EXEMPLOS erros, com texto, rótulos e confiança."""
    indices_certos = [i for i in range(len(textos)) if rotulos_preditos[i] == rotulos_verdadeiros[i]]
    indices_errados = [i for i in range(len(textos)) if rotulos_preditos[i] != rotulos_verdadeiros[i]]

    rng = random.Random(seed)
    amostra_certos = rng.sample(indices_certos, min(QTD_EXEMPLOS, len(indices_certos)))
    amostra_errados = rng.sample(indices_errados, min(QTD_EXEMPLOS, len(indices_errados)))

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

def exibir_cabecalho(tamanho_amostra: int, seed: int | None = None, completo: bool = False):
    texto = Text()
    texto.append("Regressão Logística + TF-IDF, treinado no Sentiment140\n", style="bold white")
    if completo:
        texto.append(f"Avaliado em todo o pool de holdout ({tamanho_amostra:,} tweets nunca vistos no treino)\n\n", style="white")
    else:
        texto.append(f"Avaliado em {tamanho_amostra} tweets sorteados do pool de holdout (nunca vistos no treino)\n\n", style="white")
    if seed is not None:
        texto.append(f"Modo reproduzível ativo (seed={seed}).", style="dim italic")
    elif not completo:
        texto.append(
            "Nota: a amostra é sorteada aleatoriamente a cada execução (sem seed fixa), "
            "então os números variam um pouco de uma rodada pra outra. Use --seed ou --completo se quiser comparação exata.",
            style="dim italic",
        )
    console.print(Panel(texto, title="Relatório de Avaliação do Modelo", border_style="cyan"))


def exibir_metricas_calibracao(metricas: dict):
    tabela = Table(title="Calibração e Faixa Neutra [0.4, 0.6]", show_header=True, header_style="bold")
    tabela.add_column("Indicador")
    tabela.add_column("Valor", justify="right")
    tabela.add_row("Brier Score (menor = melhor)", f"{metricas['brier']:.4f}")
    tabela.add_row("ECE (10 bins, menor = melhor)", f"{metricas['ece']:.4f}")
    tabela.add_row("Taxa na faixa neutra (0.4 < p < 0.6)", f"{metricas['taxa_neutra']:.1%}")
    tabela.add_row(
        "Acurácia seletiva (fora da faixa neutra)",
        Text(f"{metricas['acuracia_seletiva']:.1%}", style=f"bold {cor_metrica(metricas['acuracia_seletiva'])}"),
    )
    console.print(tabela)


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

    texto.append("Macro-F1 e ROC-AUC: ", style="bold")
    texto.append("avaliam equilíbrio entre as duas classes e separação probabilística independente de limiar.\n\n")

    texto.append("Brier Score e ECE: ", style="bold")
    texto.append("medem se as probabilidades previstas são bem calibradas (quanto menor, mais confiável é a porcentagem exibida).\n\n")

    texto.append("Matriz de confusão: ", style="bold")
    texto.append("mostra exatamente onde o modelo acertou (diagonal, em verde) e onde errou "
                  "(fora da diagonal, em vermelho), separando os erros por tipo.")

    console.print(Panel(texto, title="O que cada métrica significa", border_style="cyan"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Avalia o modelo treinado no holdout do Sentiment140.")
    parser.add_argument("--amostra", type=int, default=TAMANHO_AMOSTRA, help="Quantidade de tweets sorteados (padrão: 500).")
    parser.add_argument("--seed", type=int, default=None, help="Seed opcional para tornar a amostra reproduzível.")
    parser.add_argument("--completo", action="store_true", help="Avalia sobre todos os tweets de data/tweets_pool.csv.")
    parser.add_argument("--manual", type=Path, default=None, help="Avalia um CSV manual de 3 classes (ex: testdata.manual.2009.06.14.csv).")
    args = parser.parse_args()

    if args.manual is not None:
        avaliar_manual(args.manual)
    else:
        avaliar(tamanho_amostra=args.amostra, seed=args.seed, completo=args.completo)
