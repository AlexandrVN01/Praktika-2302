import torch
import cv2
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import json
from tqdm import tqdm

# Импорт всех 5 моделей
from models.mcnn import MCNN
from models.csrnet import CSRNet
from models.repsfnet import RepSFNet
from models.dmcount import DMCount
from models.can import CAN

def load_best_model(model_name):
    """
    Загрузка лучшей обученной модели из папки checkpoints
    """
    checkpoint_path = Path('checkpoints') / model_name / 'best_model.pth'
    if not checkpoint_path.exists():
        print(f"⚠️ Модель {model_name} не найдена в {checkpoint_path}")
        return None
    
    # Словарь соответствия имён моделей и классов
    model_classes = {
        'MCNN': MCNN,
        'CSRNet': CSRNet,
        'RepSFNet': RepSFNet,
        'DMCount': DMCount,
        'CAN': CAN
    }
    
    if model_name not in model_classes:
        print(f"⚠️ Неизвестная модель: {model_name}")
        return None
    
    try:
        checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
        model = model_classes[model_name]()
        model.load_state_dict(checkpoint['model_state_dict'])
        model.eval()
        best_mae = checkpoint.get('best_mae', '?')
        print(f"✅ Загружена модель: {model_name} (MAE: {best_mae})")
        return model
    except Exception as e:
        print(f"❌ Ошибка загрузки {model_name}: {e}")
        return None

def predict_image(model, image_path, model_name):
    """
    Предсказание для одного изображения
    """
    image = cv2.imread(str(image_path))
    if image is None:
        print(f"⚠️ Не удалось загрузить изображение: {image_path}")
        return None, None, 0
    
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    orig_h, orig_w = image.shape[:2]
    
    # Подготовка
    img_resized = cv2.resize(image, (256, 256))
    img_tensor = torch.from_numpy(img_resized).permute(2, 0, 1).float() / 255.0
    img_tensor = (img_tensor - torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)) / torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
    img_tensor = img_tensor.unsqueeze(0)
    
    with torch.no_grad():
        outputs = model(img_tensor)
        
        # Для DM-Count обрабатываем два выхода
        if model_name == 'DMCount':
            density, _ = outputs
        else:
            density = outputs
            
        density = density.squeeze().cpu().numpy()
    
    count = density.sum()
    density_resized = cv2.resize(density, (orig_w, orig_h))
    
    return image, density_resized, count

def get_true_count(image_path):
    """
    Получение реального количества людей из карты плотности
    """
    map_path = Path('data/test/density_maps') / f"{Path(image_path).stem}.npy"
    if map_path.exists():
        return np.load(map_path).sum()
    return None

def demo_real_images():
    """
    Демонстрация на реальных изображениях для 5 моделей
    """
    print("="*60)
    print("ДЕМОНСТРАЦИЯ НА РЕАЛЬНЫХ ДАННЫХ (5 МОДЕЛЕЙ)")
    print("="*60)
    
    # Список всех 5 моделей
    model_names = ['MCNN', 'CSRNet', 'RepSFNet', 'DMCount', 'CAN']
    
    # Загружаем модели
    models = {}
    print("\nЗагрузка моделей...")
    for name in model_names:
        model = load_best_model(name)
        if model:
            models[name] = model
    
    if not models:
        print("\n❌ Нет загруженных моделей!")
        print("Сначала обучите все модели: python train.py")
        return
    
    print(f"\n✅ Загружено моделей: {len(models)}")
    
    # Ищем тестовые изображения
    test_dir = Path('data/test/images')
    if not test_dir.exists():
        print(f"\n❌ Папка {test_dir} не найдена!")
        print("Сначала подготовьте данные: python prepare_shanghaitech.py")
        return
    
    test_images = sorted(list(test_dir.glob('*.jpg')) + list(test_dir.glob('*.png')))[:10]
    
    if not test_images:
        print("❌ Нет тестовых изображений!")
        return
    
    print(f"\nНайдено тестовых изображений: {len(test_images)}")
    
    # Создаём папку для результатов
    results_dir = Path('real_demo_results')
    results_dir.mkdir(exist_ok=True)
    
    # Статистика ошибок для всех моделей
    all_stats = {name: [] for name in models.keys()}
    
    # Обрабатываем каждое изображение
    for idx, img_path in enumerate(test_images):
        print(f"\nОбработка {idx+1}/{len(test_images)}: {img_path.name}")
        
        # Получаем реальное количество
        true_count = get_true_count(img_path)
        
        # Создаём сетку для визуализации (5 моделей × 4 колонки)
        n_models = len(models)
        fig, axes = plt.subplots(n_models, 4, figsize=(20, 5 * n_models))
        
        # Если только одна модель, делаем axes двумерным
        if n_models == 1:
            axes = axes.reshape(1, -1)
        
        # Исходное изображение (первая колонка)
        image = cv2.imread(str(img_path))
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Для каждой модели
        for model_idx, (name, model) in enumerate(models.items()):
            pred_image, density, count = predict_image(model, img_path, name)
            
            if pred_image is None:
                continue
            
            # Нормализация карты плотности для визуализации
            density_viz = (density - density.min()) / (density.max() - density.min() + 1e-6)
            
            # 1-я колонка: Исходное изображение (только для первой модели)
            if model_idx == 0:
                axes[model_idx, 0].imshow(pred_image)
                true_text = f"\nРеально: {true_count:.0f}" if true_count is not None else ""
                axes[model_idx, 0].set_title(f'Исходное изображение{true_text}', fontsize=12)
                axes[model_idx, 0].axis('off')
            else:
                axes[model_idx, 0].axis('off')
            
            # 2-я колонка: Карта плотности
            error = abs(count - true_count) if true_count is not None else 0
            error_text = f"\nОшибка: {error:.1f}" if true_count is not None else ""
            
            axes[model_idx, 1].imshow(density_viz, cmap='hot')
            axes[model_idx, 1].set_title(f'{name}\nЛюдей: {count:.0f}{error_text}', fontsize=12)
            axes[model_idx, 1].axis('off')
            
            # 3-я колонка: Наложение тепловой карты
            density_uint8 = np.uint8(255 * density_viz)
            heatmap = cv2.applyColorMap(density_uint8, cv2.COLORMAP_JET)
            heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
            heatmap_resized = cv2.resize(heatmap, (pred_image.shape[1], pred_image.shape[0]))
            overlay = cv2.addWeighted(pred_image, 0.5, heatmap_resized, 0.5, 0)
            
            axes[model_idx, 2].imshow(overlay)
            axes[model_idx, 2].set_title(f'Наложение: {count:.0f} людей', fontsize=12)
            axes[model_idx, 2].axis('off')
            
            # 4-я колонка: Статистика ошибок
            if true_count is not None:
                rel_error = error / (true_count + 1e-6)
                axes[model_idx, 3].text(0.5, 0.5, 
                    f'Реально: {true_count:.0f}\n'
                    f'Предсказано: {count:.0f}\n'
                    f'Ошибка: {error:.1f}\n'
                    f'Отн.: {rel_error:.1%}',
                    fontsize=12, ha='center', va='center',
                    transform=axes[model_idx, 3].transAxes,
                    bbox=dict(boxstyle="round", facecolor='lightgray', alpha=0.8))
                axes[model_idx, 3].axis('off')
                
                # Сохраняем статистику
                all_stats[name].append({
                    'image': img_path.name,
                    'true': float(true_count),
                    'predicted': float(count),
                    'error': float(error),
                    'relative_error': float(rel_error)
                })
            else:
                axes[model_idx, 3].axis('off')
        
        plt.tight_layout()
        plt.savefig(results_dir / f'result_{idx+1:02d}.png', dpi=150, bbox_inches='tight')
        plt.close()
    
    # Сохраняем статистику
    with open(results_dir / 'statistics.json', 'w', encoding='utf-8') as f:
        json.dump(all_stats, f, indent=2, ensure_ascii=False)
    
    # Выводим сводку
    print("\n" + "="*60)
    print("РЕЗУЛЬТАТЫ СРАВНЕНИЯ 5 МОДЕЛЕЙ")
    print("="*60)
    
    # Сортировка по средней ошибке
    sorted_models = []
    for name, stats in all_stats.items():
        if stats:
            errors = [s['error'] for s in stats]
            rel_errors = [s['relative_error'] for s in stats]
            sorted_models.append({
                'name': name,
                'mean_error': np.mean(errors),
                'median_error': np.median(errors),
                'max_error': np.max(errors),
                'mean_rel_error': np.mean(rel_errors)
            })
    
    sorted_models.sort(key=lambda x: x['mean_error'])
    
    print("\n📊 Сравнение моделей (по возрастанию ошибки):")
    print("-" * 60)
    for i, m in enumerate(sorted_models, 1):
        print(f"{i}. {m['name']}:")
        print(f"   Средняя ошибка: {m['mean_error']:.2f} человек")
        print(f"   Медианная ошибка: {m['median_error']:.2f} человек")
        print(f"   Макс. ошибка: {m['max_error']:.2f} человек")
        print(f"   Отн. ошибка: {m['mean_rel_error']:.1%}")
        print()
    
    print(f"\n✅ Результаты сохранены в папке '{results_dir}/'")
    print(f"   Всего создано {len(test_images)} визуализаций")
    print(f"   Каждая показывает сравнение всех 5 моделей на одном изображении")
    
    # Вывод лучшей модели
    if sorted_models:
        best = sorted_models[0]
        print(f"\n🏆 ЛУЧШАЯ МОДЕЛЬ: {best['name']} (MAE = {best['mean_error']:.2f})")

if __name__ == '__main__':
    demo_real_images()