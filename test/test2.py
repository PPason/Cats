from models.DenseNet import DenseNet
from models.MaxVit import MaxVit
from models.ResNet import ResNet

resnet = ResNet(12)

print(resnet.model.state_dict().keys())
print(resnet.model.fc.in_features)
print(resnet.model.fc.out_features)

densenet = DenseNet(12)

print(densenet.model.state_dict().keys())
print(densenet.model.classifier.in_features)
print(densenet.model.classifier.out_features)

maxvit = MaxVit(12)

print(maxvit.model.state_dict().keys())
print(maxvit.model.classifier[5].in_features)
print(maxvit.model.classifier[5].out_features)