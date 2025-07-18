import cv2

def segment_text_regions(imagem):
    image_area = imagem.shape[0] * imagem.shape[1]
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
            continue
        roi = imagem[y:y+h, x:x+w]
        roi_gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        white_pixels = cv2.countNonZero(roi_gray)
        density = white_pixels / area
        if density < 0.5 or density > 0.95:
            continue
        bbox = [(x, y), (x+w, y), (x+w, y+h), (x, y+h)]
        resultados.append((bbox, roi))
    return resultados

def group_text_blocks(resultados, imagem):
    resultados_ordenados = sorted(resultados, key=lambda r: (min([p[1] for p in r[0]]), min([p[0] for p in r[0]])))
    grupos = []
    altura_img = imagem.shape[0]
    largura_img = imagem.shape[1]
    limiar_vertical = int(0.1 * altura_img)
    limiar_horizontal = int(0.1 * largura_img)
    for bbox, texto, conf in resultados_ordenados:
        y_min = min([p[1] for p in bbox])
        y_max = max([p[1] for p in bbox])
        x_min = min([p[0] for p in bbox])
        x_max = max([p[0] for p in bbox])
        adicionado = False
        for grupo in grupos:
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
    # Ordenar linhas dentro de cada grupo
    for grupo in grupos:
        linhas = grupo['linhas']
        linhas_info = []
        for bbox, texto in linhas:
            y_centro = (min([p[1] for p in bbox]) + max([p[1] for p in bbox])) / 2
            x_min = min([p[0] for p in bbox])
            linhas_info.append({'bbox': bbox, 'texto': texto, 'y_centro': y_centro, 'x_min': x_min})
        linhas_agrupadas = []
        limiar_linha = int(0.05 * (grupo['y_max'] - grupo['y_min'] + 1))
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
        linhas_ordenadas = []
        for linha in sorted(linhas_agrupadas, key=lambda l: l['y_centro']):
            itens_ordenados = sorted(linha['itens'], key=lambda i: i['x_min'])
            for item in itens_ordenados:
                linhas_ordenadas.append((item['bbox'], item['texto']))
        grupo['linhas'] = linhas_ordenadas
    return grupos
