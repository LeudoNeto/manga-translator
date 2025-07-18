import cv2
import numpy as np

def criar_mascara(grupos, imagem):
    mascara = np.zeros(imagem.shape[:2], dtype=np.uint8)
    for grupo in grupos:
        x_min, x_max = grupo['x_min'], grupo['x_max']
        y_min = min([min([p[1] for p in bbox]) for bbox in grupo['bboxes']])
        y_max = grupo['y_max']
        cv2.rectangle(mascara, (x_min, y_min), (x_max, y_max), 255, -1)
    return mascara

def remover_texto(imagem, mascara):
    return cv2.inpaint(imagem, mascara, 3, cv2.INPAINT_TELEA)
