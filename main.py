import cv2
import numpy as np
from PIL import Image
from steps.segmentation import segment_text_regions, group_text_blocks
from steps.ocr import ocr_roi
from steps.translation import traduzir, corrigir_interrogacoes
from steps.clean_text import criar_mascara, remover_texto
from steps.write import escrever_texto

def traduzir_pagina(imagem_path, saida_path="pagina_traduzida.png"):
    imagem = cv2.imread(imagem_path)
    if imagem is None:
        print(f"Erro: Não foi possível carregar a imagem '{imagem_path}'")
        print("Verifique se o arquivo existe e se o caminho está correto.")
        return
    imagem_rgb = cv2.cvtColor(imagem, cv2.COLOR_BGR2RGB)

    # Segmentação
    resultados = segment_text_regions(imagem)

    # OCR
    resultados_ocr = []
    for bbox, roi in resultados:
        pil_roi = Image.fromarray(cv2.cvtColor(roi, cv2.COLOR_BGR2RGB))
        texto = ocr_roi(pil_roi)
        if texto:
            resultados_ocr.append((bbox, texto, 1.0))

    # Agrupamento e ordenação de linhas usando steps.segmentation.group_text_blocks
    grupos = group_text_blocks(resultados_ocr, imagem)

    # Visualização opcional
    # pil_bbox = Image.fromarray(imagem_rgb.copy())
    # from PIL import ImageDraw
    # draw_bbox = ImageDraw.Draw(pil_bbox)
    # for bbox, texto, conf in resultados_ocr:
    #     pts = [(p[0], p[1]) for p in bbox]
    #     draw_bbox.polygon(pts, outline=(0,255,0))
    #     draw_bbox.text((bbox[0][0], bbox[0][1]-15), texto, fill=(0,255,0))
    # pil_bbox.show(title='Rois Detectados')
    # input("Pressione Enter no terminal para continuar...")

    # pil_bbox = Image.fromarray(imagem_rgb.copy())
    # draw_bbox = ImageDraw.Draw(pil_bbox)
    # for grupo in grupos:
    #     x_min, x_max = grupo['x_min'], grupo['x_max']
    #     y_min = min([min([p[1] for p in bbox]) for bbox in grupo['bboxes']])
    #     y_max = grupo['y_max']
    #     draw_bbox.rectangle([x_min, y_min, x_max, y_max], outline=(255,0,0), width=2)
    #     draw_bbox.text((x_min, y_min-15), " | ".join([t[1] for t in grupo['linhas']]), fill=(255,0,0))
    # pil_bbox.show(title='Blocos de Texto Agrupados')
    # input("Pressione Enter no terminal para continuar...")

    # Remover texto original
    mascara = criar_mascara(grupos, imagem)
    imagem_sem_texto = remover_texto(imagem, mascara)
    imagem_pil = Image.fromarray(cv2.cvtColor(imagem_sem_texto, cv2.COLOR_BGR2RGB))

    # Escrever texto traduzido
    imagem_pil = escrever_texto(imagem_pil, grupos, traduzir, corrigir_interrogacoes)
    imagem_pil.save(saida_path)
    print(f"Página traduzida salva em: {saida_path}")

if __name__ == "__main__":
    traduzir_pagina("exemplo2.png")
