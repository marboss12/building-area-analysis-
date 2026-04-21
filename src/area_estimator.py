import cv2
import numpy as np
import matplotlib.pyplot as plt

def order_points(pts):
    """Упорядочиваем 4 точки: [top-left, top-right, bottom-right, bottom-left]"""
    rect = np.zeros((4, 2), dtype="float32")
    s = pts.sum(axis=1)
    rect[0] = pts[np.argmin(s)]
    rect[2] = pts[np.argmax(s)]
    diff = np.diff(pts, axis=1)
    rect[1] = pts[np.argmin(diff)]
    rect[3] = pts[np.argmax(diff)]
    return rect

def estimate_area_with_perspective_correction(mask, name, original_image):
    """
    Оценивает площадь, пытаясь убрать перспективные искажения.
    """
    # 1. Находим контуры
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return 0, None, None

    # Берем самый большой контур
    c = max(cnts, key=cv2.contourArea)
    
    # 2. Аппроксимируем до полигона (ищем 4 угла)
    epsilon = 0.02 * cv2.arcLength(c, True)
    approx = cv2.approxPolyDP(c, epsilon, True)
    
    # Если не нашли 4 угла, пробуем минимальный описанный прямоугольник (но он будет повернут)
    # Для зданий лучше всего работает approxPolyDP, если здание видно целиком
    if len(approx) != 4:
        # Фоллбек: берем bounding box, но это менее точно для перспективы
        x, y, w, h = cv2.boundingRect(c)
        approx = np.array([[x, y], [x + w, y], [x + w, y + h], [x, y + h]], dtype="float32")
    else:
        approx = approx.reshape(4, 2).astype("float32")

    # 3. Упорядочиваем точки
    approx = order_points(approx)
    (tl, tr, br, bl) = approx

    # 4. Вычисляем ширину и высоту "выпрямленного" здания
    widthA = np.sqrt(((br[0] - bl[0]) ** 2) + ((br[1] - bl[1]) ** 2))
    widthB = np.sqrt(((tr[0] - tl[0]) ** 2) + ((tr[1] - tl[1]) ** 2))
    maxWidth = max(int(widthA), int(widthB))

    heightA = np.sqrt(((tr[0] - br[0]) ** 2) + ((tr[1] - br[1]) ** 2))
    heightB = np.sqrt(((tl[0] - bl[0]) ** 2) + ((tl[1] - bl[1]) ** 2))
    maxHeight = max(int(heightA), int(heightB))

    # 5. Строим матрицу гомографии
    dst = np.array([
        [0, 0],
        [maxWidth - 1, 0],
        [maxWidth - 1, maxHeight - 1],
        [0, maxHeight - 1]], dtype="float32")

    M = cv2.getPerspectiveTransform(approx, dst)
    
    # 6. Трансформируем МАСКУ (не картинку, а именно маску)
    warped_mask = cv2.warpPerspective(mask, M, (maxWidth, maxHeight))
    
    # 7. Считаем площадь в пикселях выпрямленной маски
    # Это и есть наша "условная единица", максимально близкая к реальной площади фасада
    area_pixels = cv2.countNonZero(warped_mask)
    
    return area_pixels, warped_mask, approx