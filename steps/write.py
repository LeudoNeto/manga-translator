from PIL import ImageDraw, ImageFont
import textwrap

def escrever_texto(imagem_pil, grupos, traduzir, corrigir_interrogacoes, fonte_path="arial.ttf", font_size=20):
    draw_final = ImageDraw.Draw(imagem_pil)
    fonte = ImageFont.truetype(fonte_path, size=font_size)
    for grupo in grupos:
        texto_bloco = " ".join([t[1] for t in grupo['linhas']])
        texto_bloco_tratado = " ".join(
            corrigir_interrogacoes(texto_bloco)
            .replace("\n", " ")
            .replace("- ", "")
            .replace(" ,", ", ")
            .replace(" .", "")
            .replace(" !", "! ")
            .replace(" ?", "? ")
            .replace(" :", ": ")
            .replace(" ;", "; ")
            .replace(" (", "(")
            .replace(" )", ")")
            .split()
        )
        texto_traduzido = traduzir(texto_bloco_tratado)
        texto_traduzido_tratado = " ".join(
            corrigir_interrogacoes(texto_traduzido)
            .replace("\n", " ")
            .replace(",", ", ")
            .replace(".", ". ")
            .replace("!", "! ")
            .replace("?", "? ")
            .replace(":", ": ")
            .replace(";", "; ")
            .split()
        )
        x_min, x_max = grupo['x_min'], grupo['x_max']
        y_min = min([min([p[1] for p in bbox]) for bbox in grupo['bboxes']])
        linhas = textwrap.wrap(texto_traduzido_tratado, width=30)
        for i, linha in enumerate(linhas):
            draw_final.text((x_min + 2, y_min + i * 20), linha, fill=(0, 0, 0), font=fonte)
    return imagem_pil
