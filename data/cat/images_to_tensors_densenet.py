import os
import torch
from PIL import Image
from torchvision.models import DenseNet121_Weights
import torchvision.transforms.functional as TF

cats = ["Abyssinian", "Bengal", "Birman", "Bombay", "British_Shorthair", "Egyptian_Mau", "Maine_Coon", "Persian", "Ragdoll", "Russian_Blue", "Siamese", "Sphynx"]
labels = [x for x in range(len(cats))]

path = "../images"
dir_list = os.listdir(path)

t = DenseNet121_Weights.IMAGENET1K_V1.transforms()

X_tensor = None
prev = None
first = True

for f in dir_list:
    dot_index = f.rfind("_")
    race = f[:dot_index]

    if race in cats:
        img = Image.open(f"{path}/{f}")

        X_image = TF.pil_to_tensor(img)
        X_image = X_image.unsqueeze(0)

        img_transformed = t(X_image)

        if first:
            if prev is None:
                prev = img_transformed

            else:
                X_tensor = torch.cat((prev, img_transformed), dim=0)
                first = False

        else:
            X_tensor = torch.cat((X_tensor, img_transformed), dim=0)

print(X_tensor.shape)

torch.save(X_tensor.float(), "data_densenet.pt")