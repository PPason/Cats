import numpy as np
import torch

labels = torch.load("labels.pt")

labels = labels.numpy()

print(labels.shape)
print(np.sum(labels == 0))
print(np.sum(labels == 1))