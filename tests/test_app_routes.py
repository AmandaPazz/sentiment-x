import json
import sys
import unittest
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "src"))

import app as sent_app


class TestAppRoutesAndScoring(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        sent_app.app.config["TESTING"] = True
        cls.client = sent_app.app.test_client()

    def test_indice_continuo_sem_salto_na_borda_neutra(self):
        abaixo = sent_app.calcular_indice_sentimento([
            {"faixa": "neutro", "confianca": 0.599, "probabilidade_positiva": 0.599}
        ])
        acima = sent_app.calcular_indice_sentimento([
            {"faixa": "positivo", "confianca": 0.601, "probabilidade_positiva": 0.601}
        ])
        self.assertLess(abs(acima - abaixo), 1.0)
        self.assertAlmostEqual(abaixo, 19.8, places=1)
        self.assertAlmostEqual(acima, 20.2, places=1)

    def test_rotas_principais_e_refresh(self):
        resp_home = self.client.get("/")
        self.assertEqual(resp_home.status_code, 200)
        self.assertIn(b"dados-iniciais", resp_home.data)

        resp_pv = self.client.get("/paravoce")
        self.assertEqual(resp_pv.status_code, 200)

        resp_refresh = self.client.post("/refresh")
        self.assertEqual(resp_refresh.status_code, 200)
        payload = resp_refresh.get_json()
        self.assertEqual(len(payload["topicos"]), sent_app.QTD_TOPICOS_EXIBIDOS)

    def test_rota_topic_valido_e_inexistente(self):
        resp_ok = self.client.get("/topic/Taylor%20Swift")
        self.assertEqual(resp_ok.status_code, 200)
        dados = resp_ok.get_json()
        self.assertEqual(dados["nome"], "Taylor Swift")
        self.assertIn("quantidade_pool", dados)
        self.assertIn("quantidade_analisada", dados)
        self.assertGreater(len(dados["tweets"]), 0)
        self.assertLessEqual(len(dados["tweets"]), sent_app.QTD_TWEETS_POR_TOPICO)
        for tweet in dados["tweets"]:
            self.assertNotIn("sentiment_label", tweet)
            self.assertIn("explicacao", tweet)

        resp_404 = self.client.get("/topic/TopicoQueNaoExiste")
        self.assertEqual(resp_404.status_code, 404)

    def test_rota_classify_validacao_e_explicacao(self):
        resp_ok = self.client.post("/classify", json={"texto": "I really love this awesome movie!"})
        self.assertEqual(resp_ok.status_code, 200)
        dados = resp_ok.get_json()
        self.assertIn(dados["faixa"], {"positivo", "neutro", "negativo"})
        self.assertIn("probabilidade_positiva", dados)
        self.assertIn("explicacao", dados)
        self.assertGreater(len(dados["explicacao"]), 0)

        self.assertEqual(self.client.post("/classify", json={"texto": "   "}).status_code, 400)
        self.assertEqual(self.client.post("/classify", json={"texto": 12345}).status_code, 400)
        self.assertEqual(self.client.post("/classify", json={"texto": ["a"]}).status_code, 400)
        self.assertEqual(
            self.client.post("/classify", json={"texto": "x" * (sent_app.MAX_CHARS_CLASSIFY + 1)}).status_code,
            400,
        )

    def test_sessao_invalida_e_recuperada_automaticamente(self):
        with self.client.session_transaction() as sess:
            sess["seeds_topicos"] = {"TopicoInexistente": 123}

        resp = self.client.get("/")
        self.assertEqual(resp.status_code, 200)


if __name__ == "__main__":
    unittest.main()
