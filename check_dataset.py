import os
from pathlib import Path

def check_dataset_structure():
    """Проверка структуры скачанного датасета"""
    print("="*60)
    print("ПРОВЕРКА СТРУКТУРЫ ДАТАСЕТА")
    print("="*60)
    
    # Ищем папку с датасетом
    possible_paths = [
        Path("NWPU-Crowd"),
        Path("NWPU_Crowd"),
        Path("nwpu-crowd"),
        Path("data/NWPU-Crowd"),
        Path("dataset"),
        Path("datasets"),
    ]
    
    found_path = None
    for path in possible_paths:
        if path.exists():
            found_path = path
            break
    
    if found_path is None:
        print("❌ Не найдена папка с датасетом!")
        print("Пожалуйста, укажите путь к датасету:")
        print("Например: dataset_path = Path('путь/к/вашей/папке')")
        return None
    
    print(f"✅ Найден датасет: {found_path}")
    print(f"\nСодержимое:")
    for item in found_path.iterdir():
        if item.is_dir():
            print(f"  📁 {item.name}")
        else:
            print(f"  📄 {item.name}")
    
    # Ищем изображения
    images_found = list(found_path.rglob("*.jpg")) + list(found_path.rglob("*.png")) + list(found_path.rglob("*.jpeg"))
    print(f"\nНайдено изображений: {len(images_found)}")
    
    # Ищем аннотации
    json_found = list(found_path.rglob("*.json"))
    print(f"Найдено JSON-файлов: {len(json_found)}")
    
    return found_path

if __name__ == "__main__":
    dataset_path = check_dataset_structure()
    if dataset_path:
        print(f"\nИспользуйте этот путь в коде: DATA_PATH = '{dataset_path}'")