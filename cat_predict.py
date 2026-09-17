import sys
import torch
from PIL import Image
from torchvision.models import ResNet101_Weights, DenseNet121_Weights, MaxVit_T_Weights
from models.DenseNet import DenseNet
from models.DenseNet_2 import DenseNet_2
from models.MaxVit import MaxVit
from models.MaxVit_2 import MaxVit_2
from models.ResNet import ResNet
from models.ResNet_2 import ResNet_2
import torchvision.transforms.functional as TF

# argument1 = path to image
# argument2 = model name

argument1 = sys.argv[1]
argument2 = sys.argv[2]

models_names = ["ResNet", "DenseNet", "MaxVit", "ResNet_2", "DenseNet_2", "MaxVit_2"]

cats = ["Abyssinian", "Bengal", "Birman", "Bombay", "British_Shorthair", "Egyptian_Mau", "Maine_Coon", "Persian", "Ragdoll", "Russian_Blue", "Siamese", "Sphynx"]

model = None
transform = None

match argument2:
    case "ResNet":
        model = ResNet(n_classes=12)
        model.load_state_dict(torch.load("training/cat/ResNet_params.pt"))
        transform = ResNet101_Weights.IMAGENET1K_V2.transforms()

    case "DenseNet":
        model = DenseNet(n_classes=12)
        model.load_state_dict(torch.load("training/cat/DenseNet_params.pt"))
        transform = DenseNet121_Weights.IMAGENET1K_V1.transforms()

    case "MaxVit":
        model = MaxVit(n_classes=12)
        model.load_state_dict(torch.load("training/cat/MaxVit_params.pt"))
        transform = MaxVit_T_Weights.IMAGENET1K_V1.transforms()

    case "ResNet_2":
        model = ResNet_2(n_classes=12)
        model.load_state_dict(torch.load("training/cat/ResNet_2_params.pt"))
        transform = ResNet101_Weights.IMAGENET1K_V2.transforms()

    case "DenseNet_2":
        model = DenseNet_2(n_classes=12)
        model.load_state_dict(torch.load("training/cat/DenseNet_2_params.pt"))
        transform = DenseNet121_Weights.IMAGENET1K_V1.transforms()

    case "MaxVit_2":
        model = MaxVit_2(n_classes=12)
        model.load_state_dict(torch.load("training/cat/MaxVit_2_params.pt"))
        transform = MaxVit_T_Weights.IMAGENET1K_V1.transforms()

    case _:
        model = ResNet_2(n_classes=12)
        model.load_state_dict(torch.load("training/cat/ResNet_2_params.pt"))
        transform = ResNet101_Weights.IMAGENET1K_V2.transforms()

img = Image.open(f"{argument1}")

tensor_img = TF.pil_to_tensor(img)
tensor_img = tensor_img.unsqueeze(0)

transformed_tensor_img = transform(tensor_img)

model.eval()

with torch.no_grad():
    prediction = model(transformed_tensor_img)

    print(f"{cats[torch.argmax(prediction)]}")

    print("==================================")

    predictions_softmax = torch.softmax(prediction, dim=1)

    for n_cat_race in range(len(cats)):
        print(f"{cats[n_cat_race]} | {(predictions_softmax[0, n_cat_race]*100):.3f}%")