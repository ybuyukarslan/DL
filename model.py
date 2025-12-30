import torch
import torch.nn as nn
from torchvision import models

class Network(nn.Module):
    def __init__(self):
        super().__init__()

        # VGG16 
        vgg16 = models.vgg16(weights=models.VGG16_Weights.DEFAULT)

        
        for param in vgg16.features.parameters():
            param.requires_grad = False  

   
        num_features = vgg16.classifier[0].in_features  # 25088 
        vgg16.classifier = nn.Sequential(
            nn.Linear(num_features, 512),  # 25088 → 512 
            nn.ReLU(),
            nn.Dropout(0.5),  
            nn.Linear(512, 64),  # 512 → 64
            nn.ReLU(),
            nn.Linear(64, 8)  #8
        )

        self.vgg16 = vgg16                                  

    def forward(self, x):
        return self.vgg16(x)

    def save_model(self):
        torch.save(self.state_dict(), 'model.pth')


