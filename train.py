import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from tqdm import tqdm
import os
import json
from pathlib import Path
from utils.data_loader import create_dataloaders
from models.mcnn import MCNN
from models.csrnet import CSRNet
from models.repsfnet import RepSFNet
from models.dmcount import DMCount
from models.can import CAN

class CrowdCounter:
    def __init__(self, model_name, model, device='cpu'):
        self.model_name = model_name
        self.model = model.to(device)
        self.device = device
        self.criterion = nn.MSELoss()
        self.best_mae = float('inf')
        self.history = {'train_loss': [], 'val_loss': [], 'val_mae': [], 'val_mse': []}
        
    def train_epoch(self, train_loader, optimizer):
        self.model.train()
        epoch_loss = 0
        for batch in tqdm(train_loader, desc='Training'):
            images = batch['image'].to(self.device)
            density_maps = batch['density_map'].to(self.device)
            optimizer.zero_grad()
            outputs = self.model(images)
            
            if self.model_name == 'DMCount':
                density, ot_map = outputs
                # Ресайзим целевые карты к размеру выхода модели
                if density.shape[2:] != density_maps.shape[2:]:
                    target_resized = nn.functional.interpolate(
                        density_maps, size=density.shape[2:], mode='bilinear', align_corners=False
                    )
                else:
                    target_resized = density_maps
                loss = self.criterion(density, target_resized) + self.criterion(ot_map, target_resized)
            else:
                outputs = outputs
                if outputs.shape != density_maps.shape:
                    if outputs.shape[2:] != density_maps.shape[2:]:
                        density_maps = nn.functional.interpolate(
                            density_maps, size=outputs.shape[2:], mode='bilinear', align_corners=False
                        )
                loss = self.criterion(outputs, density_maps)
            
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
        return epoch_loss / len(train_loader)
    
    def validate(self, val_loader):
        self.model.eval()
        val_loss = 0
        all_pred_counts, all_true_counts = [], []
        with torch.no_grad():
            for batch in tqdm(val_loader, desc='Validation'):
                images = batch['image'].to(self.device)
                density_maps = batch['density_map'].to(self.device)
                true_counts = batch['true_count'].to(self.device)
                outputs = self.model(images)
                
                if self.model_name == 'DMCount':
                    density, _ = outputs
                    outputs = density
                    # Ресайзим целевые карты к размеру выхода модели
                    if outputs.shape[2:] != density_maps.shape[2:]:
                        density_maps = nn.functional.interpolate(
                            density_maps, size=outputs.shape[2:], mode='bilinear', align_corners=False
                        )
                else:
                    if outputs.shape != density_maps.shape:
                        if outputs.shape[2:] != density_maps.shape[2:]:
                            density_maps = nn.functional.interpolate(
                                density_maps, size=outputs.shape[2:], mode='bilinear', align_corners=False
                            )
                
                loss = self.criterion(outputs, density_maps)
                val_loss += loss.item()
                pred_counts = outputs.view(outputs.size(0), -1).sum(dim=1)
                all_pred_counts.extend(pred_counts.cpu().numpy())
                all_true_counts.extend(true_counts.cpu().numpy())
        mae = np.mean(np.abs(np.array(all_true_counts) - np.array(all_pred_counts)))
        mse = np.sqrt(np.mean((np.array(all_true_counts) - np.array(all_pred_counts))**2))
        return val_loss / len(val_loader), mae, mse
    
    def train(self, train_loader, val_loader, epochs=20, lr=1e-4, save_dir='checkpoints'):
        optimizer = optim.Adam(self.model.parameters(), lr=lr)
        scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.5)
        save_dir = Path(save_dir) / self.model_name
        save_dir.mkdir(parents=True, exist_ok=True)
        print(f"Начало обучения {self.model_name}")
        print(f"Параметров: {sum(p.numel() for p in self.model.parameters()):,}")
        
        for epoch in range(1, epochs + 1):
            train_loss = self.train_epoch(train_loader, optimizer)
            val_loss, mae, mse = self.validate(val_loader)
            self.history['train_loss'].append(float(train_loss))
            self.history['val_loss'].append(float(val_loss))
            self.history['val_mae'].append(float(mae))
            self.history['val_mse'].append(float(mse))
            scheduler.step()
            print(f"\nEpoch {epoch}/{epochs}")
            print(f"Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}")
            print(f"MAE: {mae:.2f}, MSE: {mse:.2f}")
            if mae < self.best_mae:
                self.best_mae = mae
                torch.save({
                    'model_state_dict': self.model.state_dict(),
                    'best_mae': mae
                }, save_dir / 'best_model.pth')
                print(f"✓ Сохранена лучшая модель с MAE: {mae:.2f}")
        
        # Сохранение истории
        with open(save_dir / 'training_history.json', 'w') as f:
            json.dump(self.history, f, indent=2)
        
        return self.history

def main():
    DATA_DIR = 'data'
    BATCH_SIZE = 4
    EPOCHS = 20
    DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Устройство: {DEVICE}")
    
    if not Path(DATA_DIR).exists():
        print("❌ Данные не найдены! Запустите prepare_shanghaitech.py")
        return
    
    train_loader, val_loader = create_dataloaders(
        os.path.join(DATA_DIR, 'train'), os.path.join(DATA_DIR, 'val'), BATCH_SIZE
    )
    print(f"Тренировочных: {len(train_loader.dataset)}, Валидационных: {len(val_loader.dataset)}")
    
    models_config = [
        ('MCNN', MCNN()),
        ('CSRNet', CSRNet()),
        ('RepSFNet', RepSFNet()),
        ('DMCount', DMCount()),
        ('CAN', CAN()),
    ]
    
    results = {}
    
    for model_name, model in models_config:
        print(f"\n{'='*60}\nОбучение: {model_name}\n{'='*60}")
        counter = CrowdCounter(model_name, model, DEVICE)
        counter.train(train_loader, val_loader, epochs=EPOCHS, save_dir='checkpoints')
        results[model_name] = {'best_mae': counter.best_mae}
        del model, counter
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    
    print("\n" + "="*60)
    print("СРАВНЕНИЕ РЕЗУЛЬТАТОВ (5 МОДЕЛЕЙ)")
    print("="*60)
    sorted_results = sorted(results.items(), key=lambda x: x[1]['best_mae'])
    for i, (name, res) in enumerate(sorted_results, 1):
        print(f"{i}. {name}: MAE = {res['best_mae']:.2f}")

if __name__ == '__main__':
    main()