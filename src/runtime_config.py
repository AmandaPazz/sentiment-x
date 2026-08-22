"""
Configura o ambiente das bibliotecas numéricas antes de elas serem importadas.

NumPy, SciPy e Scikit-learn podem usar OpenBLAS/OpenMP para paralelizar
operações. Em computadores com pouca memória disponível, o OpenBLAS pode tentar
criar várias threads e falhar ainda durante a inicialização do Python.
"""

import os


# Uma thread é suficiente para a inferência leve usada pelo dashboard e evita
# que cada biblioteca tente reservar memória para todos os núcleos do Windows.
_VARIAVEIS_DE_THREADS = {
    "OPENBLAS_NUM_THREADS": "1",
    "OMP_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "NUMEXPR_NUM_THREADS": "1",
    "NUMEXPR_MAX_THREADS": "1",
    "BLIS_NUM_THREADS": "1",
    "VECLIB_MAXIMUM_THREADS": "1",
}


def configurar_bibliotecas_numericas() -> None:
    """Limita as bibliotecas numéricas antes da importação do NumPy/SciPy."""
    for nome, valor in _VARIAVEIS_DE_THREADS.items():
        # Atribuição direta é intencional: uma configuração global muito alta
        # do Windows não deve prevalecer e provocar novamente falta de memória.
        os.environ[nome] = valor


_LIMITADOR_THREADS = None


def limitar_bibliotecas_ja_carregadas() -> None:
    """Aplica o limite também quando alguma biblioteca já veio pré-carregada."""
    global _LIMITADOR_THREADS

    # threadpoolctl é uma dependência do Scikit-learn. Manter o objeto em uma
    # variável global conserva o limite durante toda a execução da aplicação.
    from threadpoolctl import threadpool_limits

    _LIMITADOR_THREADS = threadpool_limits(limits=1)
