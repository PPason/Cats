import torch
from matplotlib import pyplot as plt
from torch.utils.data import TensorDataset, DataLoader
from models.CNN import CNN

X, y = torch.load("../data/data.pt"), torch.load("../data/labels.pt")

X = X.float()

cnn = CNN(12)

optimizer = torch.optim.AdamW(cnn.parameters())
loss_fn = torch.nn.CrossEntropyLoss()

n_epochs = 10
batch_size = 64

dataset = TensorDataset(X, y)
dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

losses = []

for n_epoch in range(n_epochs):

    for X_batch, y_batch in dataloader:
        optimizer.zero_grad()

        loss = loss_fn(cnn(X_batch), y_batch)
        losses.append(loss.item())
        loss.backward()

        optimizer.step()

fig, ax = plt.subplots()

ax.plot(losses)

plt.show()