import cv2
import numpy as np
import matplotlib.pyplot as plt
import os

from src.segmentation import get_masks_by_color, load_manual_masks
from src.area_estimator import estimate_area_with_perspective_correction

def visualize_results(image, masks, results):
    """Визуализация масок и выпрямленных зданий"""
    num_items = len(masks)
    
    plt.figure(figsize=(20, 10))
    
    # 1. Исходное фото с масками
    plt.subplot(1, 3, 1)
    plt.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    plt.title("Original Image")
    plt.axis('off')
    
    # 2. Маски
    plt.subplot(1, 3, 2)
    combined_mask = np.zeros_like(image[:,:,0], dtype=np.uint8)
    colors = [(255, 0, 0), (0, 255, 0), (0, 0, 255)] # R, G, B для маски
    for i, (name, mask) in enumerate(masks.items()):
        color = colors[i % len(colors)]
        # Создаем цветную маску для визуализации
        c_mask = np.zeros_like(image)
        c_mask[mask > 0] = color
        combined_mask = cv2.add(combined_mask, c_mask.astype(np.uint8))
        
    plt.imshow(cv2.cvtColor(combined_mask, cv2.COLOR_BGR2RGB))
    plt.title("Detected Masks")
    plt.axis('off')

    # 3. Результаты (выпрямленные здания)
    plt.subplot(1, 3, 3)
    # Создаем пустое полотно для коллажа выпрямленных зданий
    h, w, _ = image.shape
    collage_h, collage_w = 300, 100 * len(masks)
    collage = np.ones((collage_h, collage_w, 3), dtype=np.uint8) * 255
    
    current_x = 10
    for i, (name, result) in enumerate(results.items()):
        area, warped_mask, _ = result
        if warped_mask is not None:
            # Рисуем миниатюру выпрямленной маски
            wm_resized = cv2.resize(warped_mask, (None, None), fx=0.2, fy=0.2) # Уменьшаем для коллажа
            # Превращаем в цветную
            wm_color = cv2.cvtColor(wm_resized, cv2.COLOR_GRAY2BGR)
            wm_color[wm_resized > 0] = [255, 0, 0] # Красный цвет здания
            
            # Вставляем в коллаж
            wh, ww, _ = wm_color.shape
            if current_x + ww < collage_w:
                collage[10:10+wh, current_x:current_x+ww] = wm_color
                # Подпись площади
                cv2.putText(collage, f"{name}: {area}", (current_x, 10 + wh + 20), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
                current_x += ww + 20

    plt.imshow(collage)
    plt.title("Warped Facades & Areas")
    plt.axis('off')
    
    plt.tight_layout()
    plt.savefig('result_visualization.png')
    print("Визуализация сохранена в result_visualization.png")

def main():
    image_path = 'images/buildings.jpg'
    
    if not os.path.exists(image_path):
        print(f"Ошибка: Файл {image_path} не найден. Положите фото в папку images.")
        return

    # --- Шаг 1: Получение масок ---
    # Пробуем автоматическую сегментацию по цвету
    print("Попытка автоматической сегментации по цвету...")
    masks, original_image = get_masks_by_color(image_path)
    
    if not masks:
        print("Не удалось выделить здания по цвету. Попробуйте нарисовать маски вручную.")
        # masks, original_image = load_manual_masks(image_path, 'masks')
        return

    print(f"Найдено {len(masks)} зданий.")

    # --- Шаг 2: Расчет площадей ---
    results = {}
    for name, mask in masks.items():
        area, warped_mask, corners = estimate_area_with_perspective_correction(mask, name, original_image)
        results[name] = (area, warped_mask, corners)
        print(f"Здание: {name}, Площадь (условные ед.): {area}")

    # --- Шаг 3: Визуализация ---
    visualize_results(original_image, masks, results)

if __name__ == "__main__":
    main()