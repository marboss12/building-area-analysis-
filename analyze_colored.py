import cv2
import numpy as np
import matplotlib.pyplot as plt
import os

def smart_universal_segmentation(image_path):
    """Универсальный детектор с 5 широкими диапазонами цветов."""
    image = cv2.imread(image_path)
    if image is None:
        print(f"   ⚠️ Не удалось загрузить: {image_path}")
        return [], image

    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    found_masks = []

    color_ranges = [
        ("RED", 0, 12),          # Чистый красный
        ("ORANGE", 12, 22),      # Оранжевый (твой запрос)
        ("YELLOW", 22, 38),      # Желтый
        ("GREEN", 38, 78),       # Зеленый
        ("BLUE", 100, 124),         # Синий
        ("PURPLE", 125, 150),    # Фиолетовый (твой запрос)
        ("PINK", 150, 170),      # Розовый (твой запрос)
        ("RED_WRAP", 170, 180)   # Остаток красного (для замыкания спектра)
    ]

    for name, h_lower, h_upper in color_ranges:
        lower = np.array([h_lower, 30, 40])
        upper = np.array([h_upper, 255, 255])
        
        mask = cv2.inRange(hsv, lower, upper)
        kernel = np.ones((15, 15), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        mask = cv2.dilate(mask, kernel, iterations=2)
        mask = cv2.erode(mask, kernel, iterations=1)
        
        if np.sum(mask) > 20000:
            found_masks.append((name, mask))

    # Объединение красного диапазона
    final_masks = []
    red_masks = [m for m in found_masks if "RED" in m[0]]
    other_masks = [m for m in found_masks if "RED" not in m[0]]
    
    if len(red_masks) >= 2:
        combined = cv2.bitwise_or(red_masks[0][1], red_masks[1][1])
        final_masks.append(("RED / ORANGE", combined))
    elif len(red_masks) == 1:
        final_masks.append(red_masks[0])
    final_masks.extend(other_masks)
    
    # Удаление дубликатов
    unique_masks = []
    for name, mask in final_masks:
        is_new = True
        for _, ex_mask in unique_masks:
            inter = cv2.bitwise_and(mask, ex_mask)
            if cv2.countNonZero(inter) > cv2.countNonZero(mask) * 0.4:
                is_new = False
                break
        if is_new:
            unique_masks.append((name, mask))
            
    return unique_masks, image

def calculate_area_and_warp(mask):
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours: return None, 0

    cnt = max(contours, key=cv2.contourArea)
    epsilon = 0.02 * cv2.arcLength(cnt, True)
    approx = cv2.approxPolyDP(cnt, epsilon, True)
    
    if len(approx) >= 4:
        pts = approx[:4].reshape(4, 2).astype("float32")
    else:
        x, y, w, h = cv2.boundingRect(cnt)
        pts = np.array([[x,y], [x+w,y], [x+w,y+h], [x,y+h]], dtype="float32")
        
    pts = sorted(pts, key=lambda k: k[1]) 
    top = sorted(pts[:2], key=lambda k: k[0])
    bottom = sorted(pts[2:], key=lambda k: k[0])
    ordered_pts = np.array([top[0], top[1], bottom[1], bottom[0]], dtype="float32")

    w1 = np.sqrt(((ordered_pts[3][0]-ordered_pts[2][0])**2) + ((ordered_pts[3][1]-ordered_pts[2][1])**2))
    w2 = np.sqrt(((ordered_pts[1][0]-ordered_pts[0][0])**2) + ((ordered_pts[1][1]-ordered_pts[0][1])**2))
    max_w = max(int(w1), int(w2))
    
    h1 = np.sqrt(((ordered_pts[1][0]-ordered_pts[2][0])**2) + ((ordered_pts[1][1]-ordered_pts[2][1])**2))
    h2 = np.sqrt(((ordered_pts[0][0]-ordered_pts[3][0])**2) + ((ordered_pts[0][1]-ordered_pts[3][1])**2))
    max_h = max(int(h1), int(h2))

    dst = np.array([[0,0], [max_w-1,0], [max_w-1,max_h-1], [0,max_h-1]], dtype="float32")
    M = cv2.getPerspectiveTransform(ordered_pts, dst)
    warped_mask = cv2.warpPerspective(mask, M, (max_w, max_h))
    area = cv2.countNonZero(warped_mask)
    return warped_mask, area

def process_single_file(img_path, save_path):
    """Запускает анализ для одного файла и сохраняет результат."""
    print(f"\n{'='*40}")
    print(f"📂 Файл: {os.path.basename(img_path)}")
    
    masks, image = smart_universal_segmentation(img_path)
    if not masks:
        print("   ❌ Здания не найдены. Пропуск.")
        return False

    n = len(masks)
    total_slots = 1 + 2 * n
    plt.figure(figsize=(5 * total_slots, 5))
    
    plt.subplot(1, total_slots, 1)
    plt.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    plt.title("Original Image")
    plt.axis('off')
    
    current_idx = 2
    for i, (color_name, mask) in enumerate(masks):
        warped_mask, area = calculate_area_and_warp(mask)
        print(f"   🏢 Здание #{i+1} ({color_name}): {area:,} у.е.")
        
        plt.subplot(1, total_slots, current_idx)
        plt.imshow(mask, cmap='gray')
        plt.title(f"Mask: {color_name}")
        plt.axis('off')
        current_idx += 1
        
        plt.subplot(1, total_slots, current_idx)
        plt.imshow(warped_mask, cmap='gray')
        plt.title(f"Warped #{i+1}\n{area:,}")
        plt.axis('off')
        current_idx += 1
        
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"   ✅ Сохранено: {save_path}")
    return True

def main():
    print("=== ПАКЕТНАЯ ОБРАБОТКА (001 - 016) ===")
    
    # 1. Создаем папку результатов
    results_dir = "results"
    os.makedirs(results_dir, exist_ok=True)
    
    # 2. НАСТРОЙКА: Какие файлы обрабатывать
    # Вариант А: Диапазон от 001 до 016
    files_to_process = [f"mask_{i:03d}.png" for i in range(1, 16)]
    
    # Вариант Б: Если хочешь обработать ВСЕ .png в папке masks, раскомментируй:
    # files_to_process = sorted([f for f in os.listdir("masks") if f.endswith(".png")])
    
    input_dir = "masks"
    success_count = 0
    
    for filename in files_to_process:
        input_path = os.path.join(input_dir, filename)
        if not os.path.exists(input_path):
            print(f"⏭️ Пропуск: {filename} не найден в папке {input_dir}/")
            continue
            
        # Формируем имя: mask_001.png -> 001_result.jpg
        clean_name = filename.replace("mask_", "").replace(".png", "")
        output_path = os.path.join(results_dir, f"{clean_name}_result.jpg")
        
        if process_single_file(input_path, output_path):
            success_count += 1
            
        # Очищаем график из памяти, чтобы следующий файл не рисовался поверх
        plt.close('all')
        
    print(f"\n🎉 ОБРАБОТКА ЗАВЕРШЕНА!")
    print(f"📊 Успешно обработано: {success_count} из {len(files_to_process)}")
    print(f"📁 Все результаты лежат в: {os.path.abspath(results_dir)}")

if __name__ == "__main__":
    main()