import numpy as np
import cv2
from pathlib import Path
from tqdm import tqdm
import scipy.io as sio
import argparse
import os
import shutil

def prepare_shanghaitech_dataset(source_dir, target_dir='data', part='B', num_train=100, num_val=50, num_test=30):
    source_dir = Path(source_dir)
    target_dir = Path(target_dir)
    
    part_dir = source_dir / f'part_{part}_final'
    if not part_dir.exists():
        print(f"❌ Папка {part_dir} не найдена!")
        return False
    
    print(f"Обработка ShanghaiTech Part {part}")
    
    # Создаём структуру папок
    for split in ['train', 'val', 'test']:
        for subdir in ['images', 'density_maps']:
            (target_dir / split / subdir).mkdir(parents=True, exist_ok=True)
    
    # Пути к данным (исправлено: ground_truth вместо ground-truth)
    train_images_dir = part_dir / 'train_data' / 'images'
    train_gt_dir = part_dir / 'train_data' / 'ground_truth'  # ← исправлено!
    test_images_dir = part_dir / 'test_data' / 'images'
    test_gt_dir = part_dir / 'test_data' / 'ground_truth'    # ← исправлено!
    
    # Проверяем наличие данных
    if not train_images_dir.exists():
        print(f"❌ Не найдены тренировочные изображения: {train_images_dir}")
        return False
    
    # Если папка ground_truth не найдена, пробуем ground-truth
    if not train_gt_dir.exists():
        train_gt_dir = part_dir / 'train_data' / 'ground-truth'
        if not train_gt_dir.exists():
            print(f"❌ Не найдены аннотации: {train_gt_dir}")
            return False
    
    if not test_gt_dir.exists():
        test_gt_dir = part_dir / 'test_data' / 'ground-truth'
    
    # Собираем все изображения
    all_train_images = sorted(list(train_images_dir.glob('*.jpg')))
    all_test_images = sorted(list(test_images_dir.glob('*.jpg'))) if test_images_dir.exists() else []
    
    print(f"Найдено тренировочных изображений: {len(all_train_images)}")
    print(f"Найдено тестовых изображений: {len(all_test_images)}")
    print(f"Папка аннотаций: {train_gt_dir}")
    
    # Разбиваем
    train_images = all_train_images[:num_train]
    val_images = all_train_images[num_train:num_train+num_val]
    test_images = all_test_images[:num_test] if all_test_images else all_train_images[num_train+num_val:num_train+num_val+num_test]
    
    print(f"Обучение: {len(train_images)}, Валидация: {len(val_images)}, Тест: {len(test_images)}")
    
    # Обрабатываем каждый сплит
    for split_name, images, gt_dir in [
        ('train', train_images, train_gt_dir),
        ('val', val_images, train_gt_dir),
        ('test', test_images, test_gt_dir if test_gt_dir.exists() else train_gt_dir)
    ]:
        print(f"\nОбработка {split_name}...")
        
        success_count = 0
        for img_path in tqdm(images, desc=f"Обработка {split_name}"):
            try:
                # Загружаем изображение
                image = cv2.imread(str(img_path))
                if image is None:
                    continue
                
                height, width = image.shape[:2]
                
                # Ищем файл с аннотациями
                mat_file = None
                # Пробуем разные варианты названий
                for name_pattern in [
                    f'GT_{img_path.stem}.mat',      # GT_IMG_1.mat
                    f'{img_path.stem}.mat',          # IMG_1.mat
                ]:
                    candidate = gt_dir / name_pattern
                    if candidate.exists():
                        mat_file = candidate
                        break
                
                if mat_file is None:
                    continue
                
                # Генерируем карту плотности
                density_map = generate_density_map_from_mat(mat_file, (height, width), target_size=(64, 64))
                
                # Сохраняем изображение
                img_name = img_path.name
                cv2.imwrite(str(target_dir / split_name / 'images' / img_name), image)
                
                # Сохраняем карту плотности
                np.save(str(target_dir / split_name / 'density_maps' / f'{img_path.stem}.npy'), density_map)
                success_count += 1
                
            except Exception as e:
                continue
        
        print(f"  Успешно обработано: {success_count} из {len(images)}")
    
    # Проверяем результат
    print("\n" + "="*50)
    print("ПРОВЕРКА РЕЗУЛЬТАТА")
    print("="*50)
    for split in ['train', 'val', 'test']:
        images_dir = target_dir / split / 'images'
        maps_dir = target_dir / split / 'density_maps'
        if images_dir.exists():
            images_count = len(list(images_dir.glob('*.jpg'))) + len(list(images_dir.glob('*.png')))
            maps_count = len(list(maps_dir.glob('*.npy'))) if maps_dir.exists() else 0
            print(f"{split}: {images_count} изображений, {maps_count} карт плотности")
        else:
            print(f"{split}: папка не найдена!")
    
    if success_count > 0:
        print("\n✅ Подготовка датасета завершена!")
        return True
    else:
        print("\n⚠️ Не удалось обработать ни одного изображения!")
        print("   Проверьте, что в папке ground_truth есть файлы .mat")
        return False

def generate_density_map_from_mat(mat_path, image_shape, target_size=(64, 64)):
    """
    Генерирует карту плотности из .mat файла с аннотациями ShanghaiTech
    """
    try:
        mat = sio.loadmat(mat_path)
        
        # Пробуем разные структуры
        annotations = None
        
        # Структура 1: image_info[0][0]['location']
        if 'image_info' in mat:
            try:
                annotations = mat['image_info'][0, 0]['location'][0, 0]
            except:
                pass
        
        # Структура 2: прямой массив точек
        if annotations is None:
            for key in ['loc', 'points', 'annotation', 'GT', 'gt']:
                if key in mat:
                    annotations = mat[key]
                    break
        
        # Структура 3: ищем любой массив с координатами
        if annotations is None:
            for key in mat.keys():
                if not key.startswith('__') and isinstance(mat[key], np.ndarray):
                    if mat[key].shape[0] == 2 or mat[key].shape[1] == 2:
                        annotations = mat[key]
                        break
        
        if annotations is None:
            return np.zeros(target_size, dtype=np.float32)
        
        # Преобразуем в список точек
        points = []
        if isinstance(annotations, np.ndarray):
            if annotations.shape[0] == 2 and annotations.shape[1] > 0:
                # Формат: 2 x N
                points = [(float(annotations[0, i]), float(annotations[1, i])) for i in range(annotations.shape[1])]
            elif annotations.shape[1] == 2 and annotations.shape[0] > 0:
                # Формат: N x 2
                points = [(float(x), float(y)) for x, y in annotations]
            else:
                try:
                    points = [(float(p[0]), float(p[1])) for p in annotations]
                except:
                    pass
        
        if not points:
            return np.zeros(target_size, dtype=np.float32)
        
        # Генерируем карту плотности
        return generate_density_map(points, image_shape, target_size)
        
    except Exception as e:
        print(f"⚠️ Ошибка чтения {mat_path}: {e}")
        return np.zeros(target_size, dtype=np.float32)

def generate_density_map(points, image_shape, target_size=(64, 64), sigma=8):
    """
    Генерирует карту плотности для списка точек
    """
    height, width = image_shape
    density_map = np.zeros((height, width), dtype=np.float32)
    
    if not points:
        return np.zeros(target_size, dtype=np.float32)
    
    # Адаптивное ядро
    points_array = np.array(points)
    
    for i, (x, y) in enumerate(points):
        # Находим расстояние до соседей
        if len(points) > 3:
            distances = np.sqrt((points_array[:, 0] - x)**2 + (points_array[:, 1] - y)**2)
            sorted_indices = np.argsort(distances)
            k = min(3, len(points) - 1)
            if k > 0:
                avg_dist = np.mean(distances[sorted_indices[1:k+1]])
            else:
                avg_dist = 10
        else:
            avg_dist = 10
        
        # Адаптивная сигма
        sigma_adaptive = 0.3 * avg_dist
        sigma_adaptive = max(4, min(15, sigma_adaptive))
        
        # Создаём гауссово ядро
        kernel_size = int(sigma_adaptive * 3) + 1
        if kernel_size % 2 == 0:
            kernel_size += 1
        
        kernel = np.zeros((kernel_size, kernel_size), dtype=np.float32)
        center = kernel_size // 2
        
        for di in range(kernel_size):
            for dj in range(kernel_size):
                dist = np.sqrt((di - center)**2 + (dj - center)**2)
                kernel[di, dj] = np.exp(-dist**2 / (2 * sigma_adaptive**2))
        
        kernel_sum = np.sum(kernel)
        if kernel_sum > 0:
            kernel = kernel / kernel_sum
        
        # Размещаем ядро
        x_int, y_int = int(round(x)), int(round(y))
        if 0 <= y_int < height and 0 <= x_int < width:
            y_start = max(0, y_int - center)
            y_end = min(height, y_int + center + 1)
            x_start = max(0, x_int - center)
            x_end = min(width, x_int + center + 1)
            
            k_y_start = center - (y_int - y_start)
            k_y_end = center + (y_end - y_int)
            k_x_start = center - (x_int - x_start)
            k_x_end = center + (x_end - x_int)
            
            try:
                density_map[y_start:y_end, x_start:x_end] += kernel[
                    k_y_start:k_y_end, k_x_start:k_x_end
                ]
            except ValueError:
                min_h = min(y_end - y_start, k_y_end - k_y_start)
                min_w = min(x_end - x_start, k_x_end - k_x_start)
                if min_h > 0 and min_w > 0:
                    density_map[y_start:y_start+min_h, x_start:x_start+min_w] += kernel[
                        k_y_start:k_y_start+min_h, k_x_start:k_x_start+min_w
                    ]
    
    # Ресайз до target_size
    density_map_resized = cv2.resize(density_map, target_size, interpolation=cv2.INTER_AREA)
    
    # Нормализуем
    if density_map_resized.sum() > 0:
        density_map_resized = density_map_resized / density_map_resized.sum() * len(points)
    
    return density_map_resized

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--source', type=str, default='NWPU-Crowd-Sample-Code-master',
                       help='Путь к папке с part_A_final/part_B_final')
    parser.add_argument('--target', type=str, default='data',
                       help='Путь для сохранения обработанных данных')
    parser.add_argument('--part', type=str, default='B',
                       help='Часть датасета: A или B')
    parser.add_argument('--train', type=int, default=100,
                       help='Количество изображений для обучения')
    parser.add_argument('--val', type=int, default=50,
                       help='Количество изображений для валидации')
    parser.add_argument('--test', type=int, default=30,
                       help='Количество изображений для теста')
    
    args = parser.parse_args()
    
    success = prepare_shanghaitech_dataset(
        source_dir=args.source,
        target_dir=args.target,
        part=args.part,
        num_train=args.train,
        num_val=args.val,
        num_test=args.test
    )
    
    if success:
        print("\n📌 Теперь запустите обучение:")
        print("   python train.py")
    else:
        print("\n⚠️ Проверьте путь к датасету и попробуйте снова:")
        print(f"   python prepare_shanghaitech.py --source 'путь/к/папке' --part B")