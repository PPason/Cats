import sys
import torch
from PIL import Image
from torchvision.models import ResNet101_Weights, DenseNet121_Weights, MaxVit_T_Weights
from models.DenseNet import DenseNet
from models.MaxVit import MaxVit
from models.ResNet import ResNet
import torchvision.transforms.functional as TF

# argument1 = path to image
# argument2 = model name

argument1 = sys.argv[1]
argument2 = sys.argv[2]

models_names = ["ResNet", "DenseNet", "MaxVit"]

model = None
transform = None

races = ["cat", "dog"]

match argument2:
    case "ResNet":
        model = ResNet(n_classes=2)
        model.load_state_dict(torch.load("training/cats_and_dogs/ResNet_params.pt"))
        transform = ResNet101_Weights.IMAGENET1K_V2.transforms()

    case "DenseNet":
        model = DenseNet(n_classes=2)
        model.load_state_dict(torch.load("training/cats_and_dogs/DenseNet_params.pt"))
        transform = DenseNet121_Weights.IMAGENET1K_V1.transforms()

    case "MaxVit":
        model = MaxVit(n_classes=2)
        model.load_state_dict(torch.load("training/cats_and_dogs/MaxVit_params.pt"))
        transform = MaxVit_T_Weights.IMAGENET1K_V1.transforms()

    case _:
        model = ResNet(n_classes=2)
        model.load_state_dict(torch.load("training/cats_and_dogs/ResNet_params.pt"))
        transform = ResNet101_Weights.IMAGENET1K_V2.transforms()

img = Image.open(f"{argument1}")

tensor_img = TF.pil_to_tensor(img)
tensor_img = tensor_img.unsqueeze(0)

if tensor_img.shape[1] != 3:
    print("Image has to have 3 channels")
    exit(0)

transformed_tensor_img = transform(tensor_img)

model.eval()

with torch.no_grad():
    prediction = model(transformed_tensor_img)

    print(f"{races[torch.argmax(prediction)]}")

    print("==================================")

    predictions_softmax = torch.softmax(prediction, dim=1)

    for n_race in range(len(races)):
        print(f"{races[n_race]} | {(predictions_softmax[0, n_race]*100):.3f}%")