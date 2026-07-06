from pathlib import Path

def find_data():
    """Поиск всех папок с данными"""
    print("="*60)
    print("ПОИСК ДАННЫХ В ПРОЕКТЕ")
    print("="*60)
    
    current_dir = Path.cwd()
    print(f"\nТекущая папка: {current_dir}")
    
    # Ищем все возможные папки с данными
    possible_data_paths = [
        current_dir / "data",
        current_dir / "NWPU-Crowd-Sample-Code-master",
        current_dir / "NWPU-Crowd-Sample-Code-master" / "part_B_final",
        current_dir / "NWPU-Crowd-Sample-Code-master" / "part_A_final",
        current_dir / "ShanghaiTech",
        current_dir / "ShanghaiTech" / "part_B_final",
        current_dir / "ShanghaiTech" / "part_A_final",
    ]
    
    print("\n🔍 Поиск папок с данными:")
    for path in possible_data_paths:
        if path.exists():
            print(f"  ✅ Найдено: {path}")
            # Проверяем содержимое
            if path.name == "data":
                for sub in ["train", "val", "test"]:
                    img_dir = path / sub / "images"
                    map_dir = path / sub / "density_maps"
                    if img_dir.exists():
                        images = len(list(img_dir.glob("*.jpg"))) + len(list(img_dir.glob("*.png")))
                        maps = len(list(map_dir.glob("*.npy"))) if map_dir.exists() else 0
                        print(f"     {sub}: {images} изображений, {maps} карт плотности")
            else:
                # Проверяем наличие подпапок train_data/test_data
                for sub in ["train_data", "test_data"]:
                    sub_path = path / sub
                    if sub_path.exists():
                        images = sub_path / "images"
                        gt = sub_path / "ground-truth"
                        if images.exists():
                            img_count = len(list(images.glob("*.jpg")))
                            gt_count = len(list(gt.glob("*.mat"))) if gt.exists() else 0
                            print(f"     {sub}: {img_count} изображений, {gt_count} аннотаций")
        else:
            print(f"  ❌ Не найдено: {path}")
    
    # Ищем любые .mat файлы
    print("\n🔍 Поиск .mat файлов (аннотаций):")
    mat_files = list(current_dir.rglob("*.mat"))
    if mat_files:
        print(f"  Найдено .mat файлов: {len(mat_files)}")
        for f in mat_files[:5]:
            print(f"    {f.relative_to(current_dir)}")
    else:
        print("  ❌ .mat файлы не найдены!")
    
    # Ищем любые .jpg файлы
    print("\n🔍 Поиск .jpg файлов (изображений):")
    jpg_files = list(current_dir.rglob("*.jpg"))
    if jpg_files:
        print(f"  Найдено .jpg файлов: {len(jpg_files)}")
        for f in jpg_files[:5]:
            print(f"    {f.relative_to(current_dir)}")
    else:
        print("  ❌ .jpg файлы не найдены!")

if __name__ == "__main__":
    find_data()