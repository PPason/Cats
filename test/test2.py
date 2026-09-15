from models.DenseNet import DenseNet
from models.ResNet import ResNet

resnet = ResNet(12)

print(resnet.model.fc.in_features)
print(resnet.model.fc.out_features)

densenet = DenseNet(12)

print(densenet.model.classifier.in_features)
print(densenet.model.classifier.out_features)