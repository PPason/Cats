import sys
import torch
from PIL import Image
from torchvision.models import ResNet101_Weights, DenseNet121_Weights, MaxVit_T_Weights
from models.DenseNet import DenseNet
from models.MaxVit import MaxVit
from models.ResNet import ResNet
from models.ResNet_2 import ResNet_2
import torchvision.transforms.functional as TF

# argument1 = path to image
# argument2 = model name

argument1 = sys.argv[1]
argument2 = sys.argv[2]

models_names = ["ResNet", "DenseNet", "MaxVit"]

dogs = ["american_bulldog", "american_pit_bull_terrier", "basset_hound", "beagle", "boxer",
        "chihuahua", "english_cocker_spaniel", "english_setter", "german_shorthaired",
        "great_pyrenees", "havanese", "japanese_chin", "keeshond", "leonberger",
        "miniature_pinscher", "newfoundland", "pomeranian", "pug", "saint_bernard",
        "samoyed", "scottish_terrier", "shiba_inu", "staffordshire_bull_terrier",
        "wheaten_terrier", "yorkshire_terrier"]

model = None
transform = None

match argument2:
    case "ResNet":
        model = ResNet(n_classes=25)
        model.load_state_dict(torch.load("training/dog/ResNet_params.pt"))
        transform = ResNet101_Weights.IMAGENET1K_V2.transforms()

    case "DenseNet":
        model = DenseNet(n_classes=25)
        model.load_state_dict(torch.load("training/dog/DenseNet_params.pt"))
        transform = DenseNet121_Weights.IMAGENET1K_V1.transforms()

    case "MaxVit":
        model = MaxVit(n_classes=25)
        model.load_state_dict(torch.load("training/dog/MaxVit_params.pt"))
        transform = MaxVit_T_Weights.IMAGENET1K_V1.transforms()

    case _:
        model = ResNet_2(n_classes=25)
        model.load_state_dict(torch.load("training/dog/ResNet_2_params.pt"))
        transform = ResNet101_Weights.IMAGENET1K_V2.transforms()

img = Image.open(f"{argument1}")

tensor_img = TF.pil_to_tensor(img)
tensor_img = tensor_img.unsqueeze(0)

transformed_tensor_img = transform(tensor_img)

model.eval()

with torch.no_grad():
    prediction = model(transformed_tensor_img)

    print(f"{dogs[torch.argmax(prediction)]}")

    print("==================================")

    predictions_softmax = torch.softmax(prediction, dim=1)

    for n_cat_race in range(len(dogs)):
        print(f"{dogs[n_cat_race]} | {(predictions_softmax[0, n_cat_race]*100):.3f}%")