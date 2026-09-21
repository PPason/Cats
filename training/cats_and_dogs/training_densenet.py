import numpy as np
import torch
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import train_test_split
from torch.utils.data import TensorDataset, DataLoader
from models.DenseNet import DenseNet
import math

random_state = 42

y = torch.load("../../data/cats_and_dogs/labels.pt")
y = y.numpy()

n_classes = 25

model = DenseNet(n_classes)
model_name = "DenseNet"

optimizer = torch.optim.AdamW(model.parameters())

loss_fn = torch.nn.CrossEntropyLoss()

n_epochs = 5
batch_size = 64

losses = None
val_losses = np.zeros((n_epochs))
accuracies = np.zeros((n_epochs))

X = torch.load("../../data/cats_and_dogs/data_densenet.pt")
X = X.numpy()

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=random_state, shuffle=True)

X_test, X_val, y_test, y_val = train_test_split(
    X_test, y_test, test_size=0.5, random_state=random_state, shuffle=True)

X_train = torch.tensor(X_train)
X_test = torch.tensor(X_test)
X_val = torch.tensor(X_val)

y_train = torch.tensor(y_train)
y_test = torch.tensor(y_test)
y_val = torch.tensor(y_val)

losses_batch = np.zeros((n_epochs, math.ceil(X_train.shape[0] / batch_size)))

train_dataset = TensorDataset(X_train, y_train)
dataloader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)

for n_epoch in range(n_epochs):
    print(f"N-th Epoch: {n_epoch}")

    for n_batch, (X_batch, y_batch) in enumerate(dataloader):
        print(f"N-th Batch: {n_batch}")

        model.train()

        optimizer.zero_grad()

        loss = loss_fn(model(X_batch), y_batch)
        losses_batch[n_epoch, n_batch] = loss.item()
        loss.backward()

        optimizer.step()

    model.eval()

    with torch.no_grad():
        val_losses[n_epoch] = loss_fn(model(X_val), y_val).item()
        accuracies[n_epoch] = balanced_accuracy_score(y_test.numpy(), torch.argmax(model(X_test), dim=1).numpy())

torch.save(model.state_dict(), f"{model_name}_params.pt")

np.save(f"losses_batch_{model_name}.npy", losses_batch)
np.save(f"losses_val_{model_name}.npy", val_losses)
np.save(f"accuracies_{model_name}.npy", accuracies)