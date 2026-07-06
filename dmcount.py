import torch
import torch.nn as nn
import torch.nn.functional as F

class DMCount(nn.Module):
    """
    DM-Count: Distribution Matching for Crowd Counting
    Использует VGG-16 бэкбон + Optimal Transport
    """
    
    def __init__(self, pretrained=False):
        super(DMCount, self).__init__()
        
        # Упрощённый бэкбон вместо VGG-16 для скорости
        self.features = nn.Sequential(
            # Блок 1: 256 -> 128
            nn.Conv2d(3, 64, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            
            # Блок 2: 128 -> 64
            nn.Conv2d(64, 128, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 128, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            
            # Блок 3: 64 -> 32
            nn.Conv2d(128, 256, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
        )
        
        # Блок 4 (dilated) - сохраняем размер 32x32
        self.dilated = nn.Sequential(
            nn.Conv2d(256, 512, 3, padding=2, dilation=2),
            nn.ReLU(inplace=True),
            nn.Conv2d(512, 512, 3, padding=2, dilation=2),
            nn.ReLU(inplace=True),
            nn.Conv2d(512, 512, 3, padding=2, dilation=2),
            nn.ReLU(inplace=True),
        )
        
        # Регрессионная головка
        self.regressor = nn.Sequential(
            nn.Conv2d(512, 256, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 128, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 1, 1),
        )
        
        # Головка для Optimal Transport (OT)
        self.ot_head = nn.Sequential(
            nn.Conv2d(512, 256, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 128, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 1, 1),
        )
        
        # Восстановление размера до 256x256 (upsampling)
        self.upsample = nn.Upsample(size=(256, 256), mode='bilinear', align_corners=True)
        
    def forward(self, x):
        features = self.features(x)
        features = self.dilated(features)
        
        density = self.regressor(features)
        ot_map = self.ot_head(features)
        
        # Upsample до исходного размера 256x256
        density = self.upsample(density)
        ot_map = self.upsample(ot_map)
        
        return density, ot_map