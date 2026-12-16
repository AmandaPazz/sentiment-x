import sys
import unittest
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "src"))

from preprocessor import aplicar_negacao, limpar_tweet, normalizar_frases_negacao


class TestPreprocessor(unittest.TestCase):
    def test_decodifica_entidades_html_e_caixa_baixa(self):
        limpo = limpar_tweet("Me &amp; my friends LOVED &quot;this&quot;!")
        self.assertEqual(limpo, "me my friends loved this")

    def test_remove_urls_mencoes_rt_e_preserva_hashtag(self):
        limpo = limpar_tweet("RT @usuario confira https://example.com/abc www.teste.com #AwesomeDay!")
        self.assertEqual(limpo, "confira awesomeday")

    def test_normalizacao_de_frases_e_contracoes_de_negacao(self):
        self.assertEqual(normalizar_frases_negacao("did not deserve"), "not deserve")
        limpo = limpar_tweet("Taylor Swift did not deserve to win")
        self.assertEqual(limpo, "taylor swift not_deserve not_to not_win")

        limpo_contracao = limpar_tweet("I don't like this movie")
        self.assertEqual(limpo_contracao, "i not_like not_this not_movie")

    def test_aplicar_negacao_respeita_escopo_de_tres_palavras(self):
        resultado = aplicar_negacao("not very good at all")
        self.assertEqual(resultado, "not_very not_good not_at all")

    def test_string_vazia_retorna_vazia(self):
        self.assertEqual(limpar_tweet(""), "")
        self.assertEqual(limpar_tweet("   @user http://a.co   "), "")


if __name__ == "__main__":
    unittest.main()
