import torchvision
from torch import nn

class MaxVit_2(nn.Module):

    def __init__(self, n_classes):
        super().__init__()

        self.model = torchvision.models.maxvit_t(weights='IMAGENET1K_V1')

        for param in self.model.parameters():
            param.requires_grad = False

        self.model.classifier[5] = nn.Linear(self.model.classifier[5].in_features, n_classes)
        self.model.classifier[5].requires_grad = True

        self.model.classifier.requires_grad = True

    def forward(self, x):
        return self.model(x)