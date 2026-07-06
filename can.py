import torch
import torch.nn as nn
import torch.nn.functional as F

class CAN(nn.Module):
    """
    CAN: Context-Aware Network for Crowd Counting
    Использует внимание к контексту для улучшения качества
    """
    
    def __init__(self):
        super(CAN, self).__init__()
        
        # Бэкбон
        self.backbone = nn.Sequential(
            # Блок 1
            nn.Conv2d(3, 64, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            
            # Блок 2
            nn.Conv2d(64, 128, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 128, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            
            # Блок 3
            nn.Conv2d(128, 256, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
        )
        
        # Модуль внимания к контексту
        self.context_attention = nn.Sequential(
            nn.Conv2d(256, 128, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 256, 1),
            nn.Sigmoid()
        )
        
        # Модуль масштабирования
        self.scale_module = nn.Sequential(
            nn.Conv2d(256, 256, 3, padding=2, dilation=2),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, 3, padding=4, dilation=4),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, 3, padding=8, dilation=8),
            nn.ReLU(inplace=True),
        )
        
        # Регрессионная головка
        self.head = nn.Sequential(
            nn.Conv2d(256, 128, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 64, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 1, 1),
        )
        
    def forward(self, x):
        # Извлечение признаков
        features = self.backbone(x)
        
        # Внимание к контексту
        attention = self.context_attention(features)
        features = features * attention + features
        
        # Масштабирование
        features = self.scale_module(features)
        
        # Регрессия
        density = self.head(features)
        
        return density