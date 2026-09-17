import numpy as np
from matplotlib import pyplot as plt

models_names = ["ResNet", "DenseNet", "MaxVit", "ResNet_2", "DenseNet_2", "MaxVit_2"]

accuracies = np.load("accuracies.npy")
losses_batch = np.load("losses_batch.npy")
losses_val = np.load("losses_val.npy")

losses_batch_mean = np.mean(losses_batch, axis=2)

print(accuracies.shape)
print(losses_batch.shape)
print(losses_val.shape)

for n_model in range(len(models_names)):
    fig, ax = plt.subplots()

    ax.set_xlabel("N-th Epoch")
    ax.set_ylabel("Loss")
    ax.set_title(f"{models_names[n_model]}")

    ax.plot(losses_batch_mean[n_model, :], label="data loss")
    ax.plot(losses_val[n_model, :], label="Validation loss")

    ax.legend()

fig, ax = plt.subplots()

ax.set_xlabel("N-th Epoch")
ax.set_ylabel("Loss")

for n_model in range(len(models_names)):
    ax.plot(losses_batch[n_model, :, :].flatten(), label=f"{models_names[n_model]}")

ax.legend()

fig, ax = plt.subplots()

ax.set_xlabel("N-th Epoch")
ax.set_ylabel("Loss")

for n_model in range(0, 3):
    ax.plot(losses_batch[n_model, :, :].flatten(), label=f"{models_names[n_model]}")

ax.set_xlabel("N-th Epoch")
ax.set_ylabel("Loss")

ax.legend()

fig, ax = plt.subplots()

ax.set_xlabel("N-th Epoch")
ax.set_ylabel("Loss")

for n_model in range(3, 6):
    ax.plot(losses_batch[n_model, :, :].flatten(), label=f"{models_names[n_model]}")

ax.set_xlabel("N-th Epoch")
ax.set_ylabel("Loss")

ax.legend()

# plt.show()

first_line = "       | 0     | 1     | 2     | 3     | 4    |"
print(first_line)

for n_model in range(accuracies.shape[0]):
    line = f"{models_names[n_model]} | "

    for n_epoch in range(accuracies.shape[1]):
        line += f"{accuracies[n_model, n_epoch]:.3f} | "

    print(line)