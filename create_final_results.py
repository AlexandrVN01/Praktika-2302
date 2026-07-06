import cv2
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import json
from demo_real import load_best_model, predict_image, get_true_count

def create_final_results():
    print("="*60)
    print("СОЗДАНИЕ 30 ФИНАЛЬНЫХ КАРТИНОК")
    print("="*60)
    
    stages = {
        'early': {'model_name': 'MCNN', 'display_name': 'MCNN (ошибка ~5)'},
        'mid': {'model_name': 'CSRNet', 'display_name': 'CSRNet (ошибка ~7)'},
        'final': {'model_name': 'RepSFNet', 'display_name': 'RepSFNet (ошибка ~54)'}
    }
    
    models = {}
    for stage, config in stages.items():
        model = load_best_model(config['model_name'])
        if model:
            models[stage] = model
            print(f"✅ Загружена: {config['display_name']}")
    
    if not models:
        return
    
    test_images = sorted(Path('data/test/images').glob('*.jpg')) + sorted(Path('data/test/images').glob('*.png'))
    test_images = test_images[:10]
    
    results_dir = Path('final_results')
    for stage in stages:
        (results_dir / stage).mkdir(parents=True, exist_ok=True)
    
    stage_stats = {}
    
    for stage, model in models.items():
        print(f"\nОбработка: {stages[stage]['display_name']}")
        stage_stats[stage] = []
        
        for idx, img_path in enumerate(test_images):
            image, density, count = predict_image(model, img_path)
            if image is None:
                continue
            
            true_count = get_true_count(img_path)
            error = abs(count - true_count) if true_count is not None else 0
            
            fig, axes = plt.subplots(1, 3, figsize=(15, 5))
            
            axes[0].imshow(image)
            title = f'Исходное'
            if true_count is not None:
                title += f'\nРеально: {true_count:.0f}'
            axes[0].set_title(title, fontsize=12)
            axes[0].axis('off')
            
            density_viz = (density - density.min()) / (density.max() - density.min() + 1e-6)
            axes[1].imshow(density_viz, cmap='hot')
            axes[1].set_title(f'Карта плотности\n{count:.0f} человек', fontsize=12)
            axes[1].axis('off')
            
            density_uint8 = np.uint8(255 * density_viz)
            heatmap = cv2.applyColorMap(density_uint8, cv2.COLORMAP_JET)
            heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
            heatmap_resized = cv2.resize(heatmap, (image.shape[1], image.shape[0]))
            overlay = cv2.addWeighted(image, 0.5, heatmap_resized, 0.5, 0)
            
            axes[2].imshow(overlay)
            axes[2].set_title(f'Наложение\n{count:.0f} человек', fontsize=12)
            axes[2].axis('off')
            
            plt.tight_layout()
            plt.savefig(results_dir / stage / f'img_{idx+1:02d}.png', dpi=150, bbox_inches='tight')
            plt.close()
            
            if true_count is not None:
                stage_stats[stage].append({'image': img_path.name, 'true': float(true_count), 
                                           'predicted': float(count), 'error': float(error)})
        
        print(f"  ✅ Создано {idx+1} картинок")
    
    with open(results_dir / 'statistics.json', 'w') as f:
        json.dump(stage_stats, f, indent=2)
    
    print(f"\n✅ 30 картинок созданы в папке 'final_results/'")

if __name__ == '__main__':
    create_final_results()