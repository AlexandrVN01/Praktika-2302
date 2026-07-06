import torch
import torch.nn as nn

class CSRNet(nn.Module):
    """Упрощённая CSRNet для быстрого обучения"""
    
    def __init__(self):
        super(CSRNet, self).__init__()
        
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
            
            # Блок 3: 64 -> 64
            nn.Conv2d(128, 256, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, 3, padding=1),
            nn.ReLU(inplace=True),
            
            # Dilated блоки
            nn.Conv2d(256, 256, 3, padding=2, dilation=2),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, 3, padding=4, dilation=4),
            nn.ReLU(inplace=True),
        )
        
        self.final_conv = nn.Conv2d(256, 1, kernel_size=1)
        
    def forward(self, x):
        x = self.features(x)
        x = self.final_conv(x)
        return x