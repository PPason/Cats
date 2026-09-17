import torch
from matplotlib import pyplot as plt
from torch.utils.data import TensorDataset, DataLoader
from models.DenseNet import DenseNet
from models.MaxVit import MaxVit
from models.ResNet import ResNet

y = torch.load("../data/cat/labels.pt")

X_resnet = torch.load("../data/cat/data_resnet.pt")
X_densenet = torch.load("../data/cat/data_densenet.pt")
X_maxvit = torch.load("../data/cat/data_maxvit.pt")

X = [X_resnet, X_densenet, X_maxvit]

n_classes = 12

models = [ResNet(n_classes), DenseNet(n_classes), MaxVit(n_classes)]
models_names = ["ResNet", "DenseNet", "MaxVit"]

optimizers = [torch.optim.AdamW(models[0].parameters()), torch.optim.AdamW(models[1].parameters()), torch.optim.AdamW(models[2].parameters())]
loss_fns = [torch.nn.CrossEntropyLoss(), torch.nn.CrossEntropyLoss(), torch.nn.CrossEntropyLoss()]

n_epochs = 5
batch_size = 64

losses = []

for i, model in enumerate(models):
    dataset = TensorDataset(X[i], y)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    losses_model = []

    print(f"Model: {models_names[i]}")

    for n_epoch in range(n_epochs):
        print(f"N-th Epoch: {n_epoch}")

        for n_batch, (X_batch, y_batch) in enumerate(dataloader):
            print(f"N-th Batch: {n_batch}")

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

fig.savefig("loss.png")

plt.show()