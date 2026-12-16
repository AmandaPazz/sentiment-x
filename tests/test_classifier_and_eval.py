import sys
import unittest
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "src"))

from avaliar_modelo import calcular_ece, calcular_metricas_avaliacao
from classifier import carregar_modelo, explicar_sentimento, prever_sentimento


class TestClassifierAndEval(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pipeline = carregar_modelo()

    def test_prever_sentimento_lista_vazia(self):
        self.assertEqual(prever_sentimento(self.pipeline, []), [])

    def test_prever_sentimento_coerencia_probabilidade_e_classe(self):
        resultados = prever_sentimento(
            self.pipeline,
            [
                "so excited and happy, best day ever!",
                "terrible, worst day ever, hate everything",
            ],
        )
        self.assertEqual(len(resultados), 2)
        self.assertEqual(resultados[0]["sentimento"], "positivo")
        self.assertGreaterEqual(resultados[0]["probabilidade_positiva"], 0.5)
        self.assertEqual(resultados[1]["sentimento"], "negativo")
        self.assertLess(resultados[1]["probabilidade_positiva"], 0.5)

    def test_explicar_sentimento_retorna_termos_ordenados(self):
        termos = explicar_sentimento(
            self.pipeline,
            "Taylor Swift did not deserve to win, so disappointed",
            top_k=4,
        )
        self.assertGreater(len(termos), 0)
        self.assertLessEqual(len(termos), 4)
        for item in termos:
            self.assertIn("termo", item)
            self.assertIn("peso", item)
            self.assertIn(item["direcao"], {"positivo", "negativo"})
        pesos_abs = [abs(t["peso"]) for t in termos]
        self.assertEqual(pesos_abs, sorted(pesos_abs, reverse=True))

    def test_calcular_ece_limites(self):
        self.assertAlmostEqual(calcular_ece([0, 1], [0.0, 1.0], n_bins=10), 0.0)
        self.assertEqual(calcular_ece([], []), 0.0)

    def test_calcular_metricas_avaliacao_classe_unica_nao_falha(self):
        previsoes = [
            {"sentimento": "positivo", "probabilidade_positiva": 0.85, "confianca": 0.85},
            {"sentimento": "positivo", "probabilidade_positiva": 0.55, "confianca": 0.55},
        ]
        metricas = calcular_metricas_avaliacao([1, 1], previsoes)
        self.assertIsNone(metricas["roc_auc"])
        self.assertEqual(metricas["matriz_confusao"].shape, (2, 2))
        self.assertAlmostEqual(metricas["taxa_neutra"], 0.5)
        self.assertAlmostEqual(metricas["acuracia_seletiva"], 1.0)


if __name__ == "__main__":
    unittest.main()
