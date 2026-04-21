import cv2
import numpy as np
import os

def get_masks_by_color(image_path):
    image = cv2.imread(image_path)
    if image is None:
        raise ValueError(f"Не удалось загрузить изображение: {image_path}")
    
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    masks = {}
    
    # === РАСШИРЕННЫЕ ДИАПАЗОНЫ ЦВЕТОВ ===
    color_ranges = {
        # Яркие цвета (для buildings.jpg)
        'pink': ([140, 50, 50], [170, 255, 255]),
        'blue_bright': ([100, 100, 100], [130, 255, 255]),
        'green_bright': ([40, 100, 100], [70, 255, 255]),
        
        # Нейтральные цвета (для 001-015)
        'gray_light': ([0, 0, 180], [20, 30, 240]),      # Светло-серый
        'gray_dark': ([0, 0, 80], [20, 50, 180]),        # Темно-серый
        'beige': ([15, 20, 150], [35, 60, 230]),         # Бежевый/желтоватый
        'brown': ([10, 40, 100], [20, 150, 200]),        # Коричневый
        
        # Небо (чтобы исключить)
        'sky_blue': ([100, 50, 200], [130, 255, 255]),
    }

    print(f"  [SEGMENTATION] Проверка {len(color_ranges)} цветовых диапазонов...")
    
    for name, (lower, upper) in color_ranges.items():
        lower = np.array(lower, dtype=np.uint8)
        upper = np.array(upper, dtype=np.uint8)
        mask = cv2.inRange(hsv, lower, upper)
        
        # Морфологические операции
        kernel = np.ones((5,5),np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        mask = cv2.dilate(mask, kernel, iterations=3)
        mask = cv2.erode(mask, kernel, iterations=2)
        
        pixel_count = np.sum(mask > 0)
        print(f"    {name}: {pixel_count} пикселей")
        
        if pixel_count > 5000:  # Увеличенный порог
            masks[name] = mask
            print(f"    -> ДОБАВЛЕНА маска {name}")
            
    return masks, image

def load_manual_masks(image_path, masks_dir):
    """
    Загрузка масок, нарисованных вручную.
    """
    print(f"  [SEGMENTATION] Поиск ручных масок в {masks_dir}...")
    image = cv2.imread(image_path)
    masks = {}
    
    if not os.path.exists(masks_dir):
        print(f"  [WARNING] Папка {masks_dir} не существует")
        return masks, image

    files = os.listdir(masks_dir)
    print(f"  [SEGMENTATION] Найдено файлов: {files}")
    
    for filename in files:
        if filename.endswith('.png') or filename.endswith('.jpg'):
            mask_path = os.path.join(masks_dir, filename)
            mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
            if mask is not None:
                if mask.shape != image.shape[:2]:
                    mask = cv2.resize(mask, (image.shape[1], image.shape[0]))
                masks[filename.split('.')[0]] = mask
                print(f"  [OK] Загружена маска: {filename}")
                
    return masks, image