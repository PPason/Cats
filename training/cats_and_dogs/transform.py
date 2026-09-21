import numpy as np

accuracies_resnet = np.load("accuracies_ResNet.npy")
accuracies_densenet = np.load("accuracies_DenseNet.npy")
accuracies_maxvit = np.load("accuracies_MaxVit.npy")

print(accuracies_resnet.shape)
print(accuracies_densenet.shape)
print(accuracies_maxvit.shape)

accuracies = np.stack([accuracies_resnet, accuracies_densenet, accuracies_maxvit])

print(accuracies.shape)

losses_val_resnet = np.load("losses_val_ResNet.npy")
losses_val_densenet = np.load("losses_val_DenseNet.npy")
losses_val_maxvit = np.load("losses_val_MaxVit.npy")

print(losses_val_resnet.shape)
print(losses_val_densenet.shape)
print(losses_val_maxvit.shape)

losses_val = np.stack([losses_val_resnet, losses_val_densenet, losses_val_maxvit])

print(losses_val.shape)

losses_batch_resnet = np.load("losses_batch_ResNet.npy")
losses_batch_densenet = np.load("losses_batch_DenseNet.npy")
losses_batch_maxvit = np.load("losses_batch_MaxVit.npy")

print(losses_batch_resnet.shape)
print(losses_batch_densenet.shape)
print(losses_batch_maxvit.shape)

losses_batch = np.stack([losses_batch_resnet, losses_batch_densenet, losses_batch_maxvit])

print(losses_batch.shape)

save = False

if save:
    np.save("accuracies.npy", accuracies)
    np.save("losses_val.npy", losses_val)
    np.save("losses_batch.npy", losses_batch)