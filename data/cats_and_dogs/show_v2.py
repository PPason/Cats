import torch

print(torch.load("data_resnet.pt").shape)
print(torch.load("data_densenet.pt").shape)
print(torch.load("data_maxvit.pt").shape)

print(torch.load("labels.pt").shape)