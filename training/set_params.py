import numpy as np
import json

models_names = ["ResNet", "DenseNet", "MaxVit"]
types = ["cats", "dogs", "cats_and_dogs"]

cats = np.load("cat/accuracies.npy")
dogs = np.load("dog/accuracies.npy")
cats_and_dogs = np.load("cats_and_dogs/accuracies.npy")

cats = cats[:3, :]

cats = cats[:, -1]
dogs = dogs[:, -1]
cats_and_dogs = cats_and_dogs[:, -1]

data = [cats, dogs, cats_and_dogs]

to_json = {}

for i in range(len(data)):
    s = sum(data[i])
    # print(f"{types[i]}")
    to_json[types[i]] = {}

    xd = {}

    for j in range(len(data[i])):
        # print(f"{models_names[j]} | {data[i][j]/s}")
        xd[models_names[j]] = data[i][j]/s

    to_json[types[i]] = xd

with open("../params.json", "w") as f:
    json.dump(to_json, f, indent=4)