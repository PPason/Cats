import os
from PIL import Image
import torchvision.transforms.functional as TF

path = "images"

cats = ["Abyssinian", "Bengal", "Birman", "Bombay", "British_Shorthair", "Egyptian_Mau", "Maine_Coon", "Persian", "Ragdoll", "Russian_Blue", "Siamese", "Sphynx"]

dir_list = os.listdir(path)

files = []

for f in dir_list:
    if f.endswith("mat"):
        os.remove(os.path.join(path, f))

for f in dir_list:
    dot_index = f.rfind("_")
    race = f[:dot_index]

    if race in cats:
        img = Image.open(f"images/{f}")
        img_resized = img.resize((224, 224))

        X_image = TF.pil_to_tensor(img_resized)

        if X_image.shape[0] != 3:
            files.append(f)

for f in files:
    os.remove(os.path.join(path, f))