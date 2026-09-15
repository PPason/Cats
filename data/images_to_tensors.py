import os
import torch
from PIL import Image
import torchvision.transforms.functional as TF

cats = ["Abyssinian", "Bengal", "Birman", "Bombay", "British_Shorthair", "Egyptian_Mau", "Maine_Coon", "Persian", "Ragdoll", "Russian_Blue", "Siamese", "Sphynx"]
labels = [x for x in range(len(cats))]

path = "images"
dir_list = os.listdir(path)

X = []
y = []

for f in dir_list:
    dot_index = f.rfind("_")
    race = f[:dot_index]

    if race in cats:
        img = Image.open(f"images/{f}")
        img_resized = img.resize((224, 224))

        X_image = TF.pil_to_tensor(img_resized)
        X.append(X_image)

        for i, cat in enumerate(cats):
            if cat == race:
                index = i
                y.append(index)
                break

X_tensor = None
prev = None

prev = X[0]

for i, img in enumerate(X):
    if i == 0:
        continue

    if i == 1:
        X_tensor = torch.cat((torch.unsqueeze(prev, 0), torch.unsqueeze(img, 0)), dim=0)
        continue

    X_tensor = torch.cat((X_tensor, torch.unsqueeze(img, 0)), dim=0)

y_tensor = torch.tensor(y)

print(X_tensor.shape)
print(y_tensor.shape)

torch.save(X_tensor, "data.pt")
torch.save(y_tensor, "labels.pt")