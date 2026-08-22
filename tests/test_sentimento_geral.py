import sys
import unittest
from pathlib import Path

# Permite importar app.py sem instalar o projeto como pacote.
RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "src"))

from app import classificar_sentimento_geral


class TestClassificacaoSentimentoGeral(unittest.TestCase):
    def setUp(self):
        self.percentuais = {"positivo": 30.0, "neutro": 20.0, "negativo": 50.0}

    def test_cenario_do_bug_e_negativo(self):
        resultado = classificar_sentimento_geral(self.percentuais, -21.5)
        self.assertEqual(resultado["classe"], "Negativo")
        self.assertEqual(resultado["tipo"], "negativo")
        self.assertEqual(resultado["cor"], "#F4212E")
        self.assertEqual(resultado["valor_medidor"], -21.5)
        self.assertIn("50.0% de tweets negativos", resultado["texto_badge"])

    def test_limites_da_faixa_neutra_sao_inclusivos(self):
        resultado_negativo = classificar_sentimento_geral(self.percentuais, -5)
        resultado_positivo = classificar_sentimento_geral(self.percentuais, 5)
        self.assertEqual(resultado_negativo["classe"], "Neutro")
        self.assertEqual(resultado_positivo["classe"], "Neutro")
        self.assertEqual(resultado_negativo["cor"], "#FFD400")

    def test_valores_fora_da_faixa_neutra_usam_o_sinal_do_indice(self):
        self.assertEqual(classificar_sentimento_geral(self.percentuais, -5.1)["classe"], "Negativo")
        self.assertEqual(classificar_sentimento_geral(self.percentuais, 5.1)["classe"], "Positivo")
        self.assertEqual(classificar_sentimento_geral(self.percentuais, -19.9)["classe"], "Negativo")
        self.assertEqual(classificar_sentimento_geral(self.percentuais, 19.9)["classe"], "Positivo")

    def test_valor_do_medidor_e_limitado_a_escala(self):
        self.assertEqual(classificar_sentimento_geral(self.percentuais, -150)["valor_medidor"], -100.0)
        self.assertEqual(classificar_sentimento_geral(self.percentuais, 150)["valor_medidor"], 100.0)


if __name__ == "__main__":
    unittest.main()
