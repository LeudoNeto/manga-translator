from googletrans import Translator
import re

translator = Translator()

def corrigir_interrogacoes(texto):
    return re.sub(r'z(?=\s|$)', '?', texto)

def traduzir(texto_en):
    resultado = translator.translate(texto_en, src='en', dest='pt')
    return resultado.text
