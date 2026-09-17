import torch
from matplotlib import pyplot as plt
from sklearn.model_selection import train_test_split
from torch.utils.data import TensorDataset, DataLoader
from models.DenseNet import DenseNet
from models.MaxVit import MaxVit
from models.ResNet import ResNet

y = torch.load("../data/cat/labels.pt")

X_resnet = torch.load("../data/cat/data_resnet.pt")
X_densenet = torch.load("../data/cat/data_densenet.pt")
X_maxvit = torch.load("../data/cat/data_maxvit.pt")

random_state = 42

y = y.numpy()
X_resnet = X_resnet.numpy()
X_densenet = X_densenet.numpy()
X_maxvit = X_maxvit.numpy()

X_train_resnet, X_test_resnet, y_train_resnet, y_test_resnet = train_test_split(
    X_resnet, y, test_size=0.2, random_state=random_state, shuffle=True)

X_train_densenet, X_test_densenet, y_train_densenet, y_test_densenet = train_test_split(
    X_densenet, y, test_size=0.2, random_state=random_state, shuffle=True)

X_train_maxvit, X_test_maxvit, y_train_maxvit, y_test_maxvit = train_test_split(
    X_maxvit, y, test_size=0.2, random_state=random_state, shuffle=True)

X_test_resnet, X_val_resnet, y_test_resnet, y_val_resnet = train_test_split(
    X_test_resnet, y_test_resnet, test_size=0.5, random_state=random_state, shuffle=True)

X_test_densenet, X_val_densenet, y_test_densenet, y_val_densenet = train_test_split(
    X_test_densenet, y_test_densenet, test_size=0.5, random_state=random_state, shuffle=True)

X_test_maxvit, X_val_maxvit, y_test_maxvit, y_val_maxvit = train_test_split(
    X_test_maxvit, y_test_maxvit, test_size=0.5, random_state=random_state, shuffle=True)

X = [[torch.tensor(X_train_resnet), torch.tensor(X_val_resnet), torch.tensor(X_test_resnet)],
     [torch.tensor(X_train_densenet), torch.tensor(X_val_densenet), torch.tensor(X_test_densenet)],
     [torch.tensor(X_train_maxvit), torch.tensor(X_val_maxvit), torch.tensor(X_test_maxvit)]]

y = [[torch.tensor(y_train_resnet), torch.tensor(y_val_resnet), torch.tensor(y_test_resnet)],
     [torch.tensor(y_train_densenet), torch.tensor(y_val_densenet), torch.tensor(y_test_densenet)],
     [torch.tensor(y_train_maxvit), torch.tensor(y_val_maxvit), torch.tensor(y_test_maxvit)]]

n_classes = 12

models = [ResNet(n_classes), DenseNet(n_classes), MaxVit(n_classes)]
models_names = ["ResNet", "DenseNet", "MaxVit"]

optimizers = [torch.optim.AdamW(models[0].parameters()), torch.optim.AdamW(models[1].parameters()), torch.optim.AdamW(models[2].parameters())]
loss_fns = [torch.nn.CrossEntropyLoss(), torch.nn.CrossEntropyLoss(), torch.nn.CrossEntropyLoss()]

n_epochs = 1
batch_size = 64

losses = []
val_losses = []

for i, model in enumerate(models):
    train_dataset = TensorDataset(X[i][0], y[i][0])
    dataloader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)

    losses_model = []
    val_losses_model = []

    X_val, y_val = X[i][1], y[i][1]
    X_test, y_test = X[i][2], y[i][2]

    print(f"Model: {models_names[i]}")

    for n_epoch in range(n_epochs):
        print(f"N-th Epoch: {n_epoch}")

        for n_batch, (X_batch, y_batch) in enumerate(dataloader):
            print(f"N-th Batch: {n_batch}")

            model.train()

            optimizers[i].zero_grad()

            loss = loss_fns[i](model(X_batch), y_batch)
            losses_model.append(loss.item())
            loss.backward()

            optimizers[i].step()

            model.eval()

            with torch.no_grad():
                val_loss = loss_fns[i](model(X_val), y_val)

            val_losses_model.append(val_loss.item())

    losses.append(losses_model)
    val_losses.append(val_losses_model)

fig, ax = plt.subplots()

for i, loss in enumerate(losses):
    ax.plot(loss, label=f"{models_names[i]}")

ax.legend()

for n_model in range(len(models)):
    fig, ax = plt.subplots()

    ax.plot(val_losses[n_model], label=f"val loss {models_names[n_model]}")
    ax.plot(losses[n_model], label=f"loss {models_names[n_model]}")

    ax.legend()

plt.show()