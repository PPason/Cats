import os
import sys
import torch
from PIL import Image
from torchvision.models import ResNet101_Weights, DenseNet121_Weights, MaxVit_T_Weights
from models.DenseNet import DenseNet
from models.MaxVit import MaxVit
from models.ResNet import ResNet
import torchvision.transforms.functional as TF
import json

# argument1 = path to image

argument1 = sys.argv[1]

with open('params.json') as f:
    d = json.load(f)

models_names = ["ResNet", "DenseNet", "MaxVit"]

races = ["cat", "dog"]

models = [ResNet, DenseNet, MaxVit]

transforms = [ResNet101_Weights.IMAGENET1K_V2.transforms(),
              DenseNet121_Weights.IMAGENET1K_V1.transforms(),
              MaxVit_T_Weights.IMAGENET1K_V1.transforms()]

img = Image.open(f"{argument1}")

tensor_img = TF.pil_to_tensor(img)
tensor_img = tensor_img.unsqueeze(0)

if tensor_img.shape[1] != 3:
    print("Image has to have 3 channels")
    exit(0)

to_json = {}

cat_or_dog_prediction = None

cat_or_dog_params = ["training/cats_and_dogs/ResNet_params.pt", "training/cats_and_dogs/DenseNet_params.pt", "training/cats_and_dogs/MaxVit_params.pt"]

for i, (model, t) in enumerate(zip(models, transforms)):
    transformed_tensor_img = t(tensor_img)

    model = model(len(races))
    model.load_state_dict(torch.load(f"{cat_or_dog_params[i]}"))
    model.eval()

    with torch.no_grad():
        prediction = model(transformed_tensor_img) * d["cats_and_dogs"][models_names[i]]

        if cat_or_dog_prediction is None:
            cat_or_dog_prediction = prediction

        else:
            cat_or_dog_prediction += prediction

# print(f"Race:{races[torch.argmax(cat_or_dog_prediction)]}")

predictions_softmax = torch.softmax(cat_or_dog_prediction, dim=1)

to_json["race"] = {f"{races[torch.argmax(cat_or_dog_prediction)]}": predictions_softmax[0, torch.argmax(cat_or_dog_prediction)].item()}

# for n_race in range(len(races)):
#     print(f"{races[n_race]}: {(predictions_softmax[0, n_race]*100):.3f}%")

# cat
if torch.argmax(cat_or_dog_prediction) == 0:
    cats = ["Abyssinian", "Bengal", "Birman", "Bombay", "British Shorthair", "Egyptian Mau", "Maine Coon", "Persian",
            "Ragdoll", "Russian_Blue", "Siamese", "Sphynx"]

    cat_breed_prediction = None

    cat_params = ["training/cat/ResNet_params.pt", "training/cat/DenseNet_params.pt", "training/cat/MaxVit_params.pt"]

    for i, (model, t) in enumerate(zip(models, transforms)):
        transformed_tensor_img = t(tensor_img)

        model = model(len(cats))
        model.load_state_dict(torch.load(f"{cat_params[i]}"))
        model.eval()

        with torch.no_grad():
            prediction = model(transformed_tensor_img) * d["cats"][models_names[i]]

            if cat_breed_prediction is None:
                cat_breed_prediction = prediction

            else:
                cat_breed_prediction += prediction

    # print(f"Breed: {cats[torch.argmax(cat_breed_prediction)]}")

    predictions_softmax = torch.softmax(cat_breed_prediction, dim=1)

    breeds = {}
    for n_cat_breed in range(len(cats)):
        breeds[cats[n_cat_breed]] = (predictions_softmax[0, n_cat_breed].item())
        # print(f"{cats[n_cat_breed]} | {(predictions_softmax[0, n_cat_breed] * 100):.3f}%")

    breeds_sorted = dict(sorted(breeds.items(), key=lambda item: item[1], reverse=True))

    # for key, value in breeds_sorted.items():
    #     print(f"{key}: {value*100:.3f}%")

    to_json["breed"] = breeds_sorted

# dog
else:
    dogs = ["American Bulldog", "American Pitbull terrier", "Basset Hound", "Beagle", "Boxer",
            "Chihuahua", "English Cocker Spaniel", "English Setter", "German Shorthaired",
            "Great Pyrenees", "Havanese", "Japanese Chin", "Keeshond", "Leonberger",
            "Miniature Pinscher", "Newfoundland", "Pomeranian", "Pug", "Saint Bernard",
            "Samoyed", "Scottish Terrier", "Shiba Inu", "Staffordshire Bullterrier",
            "Wheaten Terrier", "Yorkshire Terrier"]

    dog_breed_prediction = None

    dog_params = ["training/dog/ResNet_params.pt", "training/dog/DenseNet_params.pt", "training/dog/MaxVit_params.pt"]

    for i, (model, t) in enumerate(zip(models, transforms)):
        transformed_tensor_img = t(tensor_img)

        model = model(len(dogs))
        model.load_state_dict(torch.load(f"{dog_params[i]}"))
        model.eval()

        with torch.no_grad():
            prediction = model(transformed_tensor_img) * d["dogs"][models_names[i]]

            if dog_breed_prediction is None:
                dog_breed_prediction = prediction

            else:
                dog_breed_prediction += prediction

    # print(f"Breed: {dogs[torch.argmax(dog_breed_prediction)]}")

    predictions_softmax = torch.softmax(dog_breed_prediction, dim=1)

    breeds = {}
    for n_cat_breed in range(len(dogs)):
        breeds[dogs[n_cat_breed]] = (predictions_softmax[0, n_cat_breed].item())
        # print(f"{dogs[n_cat_breed]} | {(predictions_softmax[0, n_cat_breed] * 100):.3f}%")

    breeds_sorted = dict(sorted(breeds.items(), key=lambda item: item[1], reverse=True))

    # for key, value in breeds_sorted.items():
    #     print(f"{key}: {value*100:.3f}%")

    to_json["breed"] = breeds_sorted

f_name_to_save = os.path.basename(argument1)
dot_index = f_name_to_save.find(".")
f_name = f_name_to_save[:dot_index]

with open(f"results_json/{f_name}.json", "w") as f:
    json.dump(to_json, f, indent=4)

print("Saved successfully")