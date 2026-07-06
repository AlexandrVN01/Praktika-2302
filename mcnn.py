import torch
import torch.nn as nn

class MCNN(nn.Module):
    """Multi-Column Convolutional Neural Network для подсчёта толпы"""
    
    def __init__(self, input_channels=3):
        super(MCNN, self).__init__()
        
        # Первая колонка (большие ядра)
        self.column1 = nn.Sequential(
            nn.Conv2d(input_channels, 16, kernel_size=9, padding=4),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, kernel_size=7, padding=3),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 16, kernel_size=7, padding=3),
            nn.ReLU(inplace=True),
            nn.Conv2d(16, 8, kernel_size=7, padding=3),
            nn.ReLU(inplace=True),
        )
        
        # Вторая колонка (средние ядра)
        self.column2 = nn.Sequential(
            nn.Conv2d(input_channels, 20, kernel_size=7, padding=3),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(20, 40, kernel_size=5, padding=2),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(40, 20, kernel_size=5, padding=2),
            nn.ReLU(inplace=True),
            nn.Conv2d(20, 10, kernel_size=5, padding=2),
            nn.ReLU(inplace=True),
        )
        
        # Третья колонка (малые ядра)
        self.column3 = nn.Sequential(
            nn.Conv2d(input_channels, 24, kernel_size=5, padding=2),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(24, 48, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(48, 24, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(24, 12, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
        )
        
        # Объединение и финальный слой
        self.final_conv = nn.Conv2d(30, 1, kernel_size=1)
        
    def forward(self, x):
        x1 = self.column1(x)
        x2 = self.column2(x)
        x3 = self.column3(x)
        x = torch.cat([x1, x2, x3], dim=1)
        x = self.final_conv(x)
        return x