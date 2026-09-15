import torchvision
from torch import nn

class ResNet(nn.Module):

    def __init__(self, n_classes):
        super().__init__()

        self.model = torchvision.models.resnet101(weights='IMAGENET1K_V1')

        for param in self.model.parameters():
            param.requires_grad = False

        self.model.fc = nn.Linear(self.model.fc.in_features, n_classes)
        self.model.fc.requires_grad = True

    def forward(self, x):
        return self.model(x)