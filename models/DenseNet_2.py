import torchvision
from torch import nn

class DenseNet_2(nn.Module):

    def __init__(self, n_classes):
        super().__init__()

        self.model = torchvision.models.densenet121(weights='IMAGENET1K_V1')

        for param in self.model.parameters():
            param.requires_grad = False

        self.model.classifier = nn.Linear(self.model.classifier.in_features, n_classes)
        self.model.classifier.requires_grad = True

        self.model.features.norm5.requires_grad = True
        self.model.features.denseblock4.denselayer16.requires_grad = True

    def forward(self, x):
        return self.model(x)