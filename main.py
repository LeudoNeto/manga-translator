import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from transformers import TrOCRProcessor, VisionEncoderDecoderModel
from googletrans import Translator
import torch
import textwrap
import re

# ====== 1. OCR com TrOCR + segmentação OpenCV ======
trocr_processor = TrOCRProcessor.from_pretrained("microsoft/trocr-base-handwritten")
trocr_model = VisionEncoderDecoderModel.from_pretrained("microsoft/trocr-base-handwritten")

# ====== 2. Modelo de tradução NLLB en → pt ======

translator = Translator()

def corrigir_interrogacoes(texto):
    return re.sub(r'z(?=\s|$)', '?', texto)

def traduzir(texto_en):
    # Tradução usando Google Tradutor
    resultado = translator.translate(texto_en, src='en', dest='pt')
    return resultado.text

# ====== 3. Função principal ======
def traduzir_pagina(imagem_path, saida_path="pagina_traduzida.png"):
    # Carregar imagem original
    imagem = cv2.imread(imagem_path)
    
    # Verificar se a imagem foi carregada corretamente
    if imagem is None:
        print(f"Erro: Não foi possível carregar a imagem '{imagem_path}'")
        print("Verifique se o arquivo existe e se o caminho está correto.")
        return
    
    imagem_rgb = cv2.cvtColor(imagem, cv2.COLOR_BGR2RGB)
    image_area = imagem.shape[0] * imagem.shape[1]
    original_pil = Image.fromarray(imagem_rgb)
    draw = ImageDraw.Draw(original_pil)
    altura_img = original_pil.height

    # Segmentação de regiões de texto usando OpenCV
    gray = cv2.cvtColor(imagem, cv2.COLOR_BGR2GRAY)
    _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 3))
    dilated = cv2.dilate(thresh, kernel, iterations=1)
    contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    resultados = []
    for cnt in contours:
        x, y, w, h = cv2.boundingRect(cnt)
        area = w * h
        if area < 0.0001 * image_area or area > 0.1 * image_area:
            continue  # ignora áreas muito pequenas ou muito grandes
        roi = imagem[y:y+h, x:x+w]
        roi_gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        white_pixels = cv2.countNonZero(roi_gray)
        density = white_pixels / area

        # # Mostra o ROI destacado
        # print(density)
        # cv2.imshow("ROI", roi)
        # cv2.waitKey(0)
        # cv2.destroyAllWindows()

        if density < 0.5 or density > 0.95:
            continue
        pil_roi = Image.fromarray(cv2.cvtColor(roi, cv2.COLOR_BGR2RGB))
        pixel_values = trocr_processor(images=pil_roi, return_tensors="pt").pixel_values
        with torch.no_grad():
            generated_ids = trocr_model.generate(pixel_values)
        text = trocr_processor.batch_decode(generated_ids, skip_special_tokens=True)[0]
        # Filtro: descarta regiões sem texto reconhecido
        if not text.strip():
            continue
        conf = 1.0  # TrOCR não retorna confiança, assume 1.0
        bbox = [(x, y), (x+w, y), (x+w, y+h), (x, y+h)]
        resultados.append((bbox, text, conf))


    # Agrupar linhas próximas (mesmo bloco/balão)
    # Ordena por y_min, depois por x_min
    resultados_ordenados = sorted(resultados, key=lambda r: (min([p[1] for p in r[0]]), min([p[0] for p in r[0]])))
    grupos = []
    altura_img = imagem.shape[0]
    largura_img = imagem.shape[1]
    limiar_vertical = int(0.1 * altura_img)  # 3% da altura da imagem
    limiar_horizontal = int(0.1 * largura_img)  # 40% da largura da imagem
    for bbox, texto, conf in resultados_ordenados:
        y_min = min([p[1] for p in bbox])
        y_max = max([p[1] for p in bbox])
        x_min = min([p[0] for p in bbox])
        x_max = max([p[0] for p in bbox])
        adicionado = False
        for grupo in grupos:
            # Checa se há sobreposição/proximidade suficiente entre bbox e grupo
            vertical_prox = (
                abs(y_max - grupo['y_min']) < limiar_vertical or
                abs(y_min - grupo['y_max']) < limiar_vertical or
                (y_min <= grupo['y_max'] and y_max >= grupo['y_min'])
            )
            horizontal_prox = (
                abs(x_max - grupo['x_min']) < limiar_horizontal or
                abs(x_min - grupo['x_max']) < limiar_horizontal or
                (x_min <= grupo['x_max'] and x_max >= grupo['x_min'])
            )
            if vertical_prox and horizontal_prox:
                grupo['bboxes'].append(bbox)
                grupo['linhas'].append((bbox, texto))
                grupo['y_max'] = max(grupo['y_max'], y_max)
                grupo['y_min'] = min(grupo.get('y_min', y_min), y_min)
                grupo['x_min'] = min(grupo['x_min'], x_min)
                grupo['x_max'] = max(grupo['x_max'], x_max)
                adicionado = True
                break
        if not adicionado:
            grupos.append({
                'bboxes': [bbox],
                'linhas': [(bbox, texto)],
                'y_max': y_max,
                'y_min': y_min,
                'x_min': x_min,
                'x_max': x_max
            })

    # Ordenar as linhas dentro de cada grupo considerando linhas horizontais
    for grupo in grupos:
        linhas = grupo['linhas']
        # Calcular centro y de cada bbox
        linhas_info = []
        for bbox, texto in linhas:
            y_centro = (min([p[1] for p in bbox]) + max([p[1] for p in bbox])) / 2
            x_min = min([p[0] for p in bbox])
            linhas_info.append({'bbox': bbox, 'texto': texto, 'y_centro': y_centro, 'x_min': x_min})

        # Agrupar por linhas horizontais (mesmo y_centro)
        linhas_agrupadas = []
        limiar_linha = int(0.05 * (grupo['y_max'] - grupo['y_min'] + 1))  # 5% da altura do grupo
        for info in sorted(linhas_info, key=lambda l: l['y_centro']):
            adicionado = False
            for linha in linhas_agrupadas:
                if abs(info['y_centro'] - linha['y_centro']) < limiar_linha:
                    linha['itens'].append(info)
                    linha['y_centro'] = (linha['y_centro'] * len(linha['itens']) + info['y_centro']) / (len(linha['itens']) + 1)
                    adicionado = True
                    break
            if not adicionado:
                linhas_agrupadas.append({'y_centro': info['y_centro'], 'itens': [info]})

        # Ordenar linhas de cima para baixo, e dentro de cada linha ordenar por x_min
        linhas_ordenadas = []
        for linha in sorted(linhas_agrupadas, key=lambda l: l['y_centro']):
            itens_ordenados = sorted(linha['itens'], key=lambda i: i['x_min'])
            for item in itens_ordenados:
                linhas_ordenadas.append((item['bbox'], item['texto']))
        grupo['linhas'] = linhas_ordenadas

    # Visualizar antes do agrupamento (opcional)
    pil_bbox = Image.fromarray(imagem_rgb.copy())
    draw_bbox = ImageDraw.Draw(pil_bbox)
    for bbox, texto, conf in resultados:
        pts = [(p[0], p[1]) for p in bbox]
        draw_bbox.polygon(pts, outline=(0,255,0))
        draw_bbox.text((bbox[0][0], bbox[0][1]-15), texto, fill=(0,255,0))
    pil_bbox.show(title='Rois Detectados')
    input("Pressione Enter no terminal para continuar...")

    # Visualizar agrupamento (opcional)
    pil_bbox = Image.fromarray(imagem_rgb.copy())
    draw_bbox = ImageDraw.Draw(pil_bbox)
    for grupo in grupos:
        x_min, x_max = grupo['x_min'], grupo['x_max']
        y_min = min([min([p[1] for p in bbox]) for bbox in grupo['bboxes']])
        y_max = grupo['y_max']
        draw_bbox.rectangle([x_min, y_min, x_max, y_max], outline=(255,0,0), width=2)
        draw_bbox.text((x_min, y_min-15), " | ".join([t[1] for t in grupo['linhas']]), fill=(255,0,0))
    pil_bbox.show(title='Blocos de Texto Agrupados')
    input("Pressione Enter no terminal para continuar...")

    # Criar máscara para inpainting
    mascara = np.zeros(imagem.shape[:2], dtype=np.uint8)
    for grupo in grupos:
        x_min, x_max = grupo['x_min'], grupo['x_max']
        y_min = min([min([p[1] for p in bbox]) for bbox in grupo['bboxes']])
        y_max = grupo['y_max']
        cv2.rectangle(mascara, (x_min, y_min), (x_max, y_max), 255, -1)

    # Remover texto original com inpainting
    imagem_sem_texto = cv2.inpaint(imagem, mascara, 3, cv2.INPAINT_TELEA)
    imagem_pil = Image.fromarray(cv2.cvtColor(imagem_sem_texto, cv2.COLOR_BGR2RGB))
    draw_final = ImageDraw.Draw(imagem_pil)
    fonte = ImageFont.truetype("arial.ttf", size=20)

    # Inserir texto traduzido por bloco
    for grupo in grupos:
        # Junta os textos das linhas do grupo na ordem correta
        texto_bloco = " ".join([t[1] for t in grupo['linhas']])
        print("\n[OCR BLOCO]", texto_bloco)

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
        print("\n[OCR BLOCO TRATADO]", texto_bloco_tratado)

        texto_traduzido = traduzir(texto_bloco_tratado)
        print("[TRADUÇÃO BLOCO]", texto_traduzido)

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
        print("[TRADUÇÃO BLOCO TRATADO]", texto_traduzido_tratado)
        
        x_min, x_max = grupo['x_min'], grupo['x_max']
        y_min = min([min([p[1] for p in bbox]) for bbox in grupo['bboxes']])
        # Quebra de linha automática
        linhas = textwrap.wrap(texto_traduzido_tratado, width=30)
        for i, linha in enumerate(linhas):
            draw_final.text((x_min + 2, y_min + i * 20), linha, fill=(0, 0, 0), font=fonte)

    # Salvar resultado
    imagem_pil.save(saida_path)
    print(f"Página traduzida salva em: {saida_path}")

# ====== 4. Exemplo de uso ======
if __name__ == "__main__":
    traduzir_pagina("exemplo.png")
