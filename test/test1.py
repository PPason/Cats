import torch
from matplotlib import pyplot as plt
from torch.utils.data import TensorDataset, DataLoader
from models.DenseNet import DenseNet
from models.ResNet import ResNet

y = torch.load("../data/labels.pt")
X_resnet = torch.load("../data/data_resnet.pt")
X_densenet = torch.load("../data/data_densenet.pt")

X = [X_resnet, X_densenet]

n_classes = 12

models = [ResNet(n_classes), DenseNet(n_classes)]
models_names = ["ResNet", "DenseNet"]

optimizers = [torch.optim.AdamW(models[0].parameters()), torch.optim.AdamW(models[1].parameters())]
loss_fns = [torch.nn.CrossEntropyLoss(), torch.nn.CrossEntropyLoss()]

n_epochs = 1
batch_size = 64

losses = []

for i, model in enumerate(models):
    dataset = TensorDataset(X[i], y)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    losses_model = []

    for n_epoch in range(n_epochs):

        for X_batch, y_batch in dataloader:
            optimizers[i].zero_grad()

            loss = loss_fns[i](model(X_batch), y_batch)
            losses_model.append(loss.item())
            loss.backward()

            optimizers[i].step()

    losses.append(losses_model)

fig, ax = plt.subplots()

for i, loss in enumerate(losses):
    ax.plot(loss, label=f"{models_names[i]}")

ax.legend()

plt.show()