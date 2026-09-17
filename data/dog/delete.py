import os
from PIL import Image
import torchvision.transforms.functional as TF

path = "../images"

dogs = ["american_bulldog", "american_pit_bull_terrier", "basset_hound", "beagle", "boxer",
        "chihuahua", "english_cocker_spaniel", "english_setter", "german_shorthaired",
        "great_pyrenees", "havanese", "japanese_chin", "keeshond", "leonberger",
        "miniature_pinscher", "newfoundland", "pomeranian", "pug", "saint_bernard",
        "samoyed", "scottish_terrier", "shiba_inu", "staffordshire_bull_terrier",
        "wheaten_terrier", "yorkshire_terrier"]

dir_list = os.listdir(path)

files = []

for f in dir_list:
    if f.endswith("mat"):
        os.remove(os.path.join(path, f))

for f in dir_list:
    dot_index = f.rfind("_")
    race = f[:dot_index]

    if race in dogs:
        img = Image.open(f"{path}/{f}")

        X_image = TF.pil_to_tensor(img)

        if X_image.shape[0] != 3:
            files.append(f)

for f in files:
    os.remove(os.path.join(path, f))