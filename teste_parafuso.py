import cv2
import numpy as np
import os

# --- Criar pasta para resultados, se não existir ---
os.makedirs("resultados", exist_ok=True)

# --- 1. Ler a imagem ---
img = cv2.imread("imagens/parafuso.png")

# Verificar se a imagem foi carregada
if img is None:
    raise FileNotFoundError("A imagem 'imagens/parafuso.png' não foi encontrada.")

# --- 2. Converter para escala de cinza ---
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

# --- 3. Aplicar blur para reduzir ruídos ---
blur = cv2.GaussianBlur(gray, (5,5), 0)

# --- 4. Detectar bordas com Canny ---
edges = cv2.Canny(blur, 50, 150)

# --- 4.1 Threshold com Otsu (apenas para visualização) ---
_, thresh = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

# --- 5. Encontrar contornos ---
contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

# --- 6. Selecionar o maior contorno ---
cnt = max(contours, key=cv2.contourArea)

# --- 7. Criar máscara preenchida ---
mask = np.zeros_like(gray)
cv2.drawContours(mask, [cnt], -1, 255, -1)

# --- 8. Aplicar máscara ---
isolado = cv2.bitwise_and(img, img, mask=mask)

# --- 9. Mostrar resultados ---
cv2.imshow("Original", img)
cv2.imshow("Bordas (Canny)", edges)
cv2.imshow("Threshold (visualização)", thresh)
cv2.imshow("Mascara", mask)
cv2.imshow("Parafuso Isolado", isolado)

# --- 10. Salvar resultados na pasta 'resultados' ---
cv2.imwrite("resultados/original.png", img)
cv2.imwrite("resultados/bordas.png", edges)
cv2.imwrite("resultados/threshold.png", thresh)
cv2.imwrite("resultados/mascara.png", mask)
cv2.imwrite("resultados/parafuso_isolado.png", isolado)

cv2.waitKey(0)
cv2.destroyAllWindows()
