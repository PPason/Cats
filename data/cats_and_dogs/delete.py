import os
from PIL import Image
import torchvision.transforms.functional as TF

paths = ["../more_images/cat", "../more_images/dog"]

for path in paths:

    dir_list = os.listdir(path)

    files = []

    for f in dir_list:
        if f.endswith("mat"):
            os.remove(os.path.join(path, f))

        if f.endswith("cat"):
            os.remove(os.path.join(path, f))

        if f.endswith("db"):
            os.remove(os.path.join(path, f))

    files = []

    for f in dir_list:
        dot_index = f.rfind("_")
        race = f[:dot_index]

        img = Image.open(f"{path}/{f}")

        X_image = TF.pil_to_tensor(img)

        if X_image.shape[0] != 3:
            files.append(f)

    for f in files:
        os.remove(os.path.join(path, f))