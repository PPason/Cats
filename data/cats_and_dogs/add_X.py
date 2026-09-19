import torch

paths_cat_X = ["../cat/data_resnet.pt", "../cat/data_densenet.pt", "../cat/data_maxvit.pt"]
paths_dog_X = ["../dog/data_resnet.pt", "../dog/data_densenet.pt", "../dog/data_maxvit.pt"]

paths = ["data_resnet.pt", "data_densenet.pt", "data_maxvit.pt"]
paths_to_save = ["data_resnet_new.pt", "data_densenet_new.pt", "data_maxvit_new.pt"]

for i, (cat, dog) in enumerate(zip(paths_cat_X, paths_dog_X)):
    merged = torch.cat((torch.load(cat), torch.load(dog)), dim=0)
    print(merged.shape)

    print(torch.load(paths[i]).shape)

    merged_merged = torch.cat((torch.load(paths[i]), merged), dim=0)

    print(merged_merged.shape)

    torch.save(merged_merged, paths_to_save[i])