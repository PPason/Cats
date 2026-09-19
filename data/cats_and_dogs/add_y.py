import torch

# labels
# cat = 0
# dog = 0

labels = "labels.pt"
path_to_save = "labels.pt"
path_cat_y = "../cat/labels.pt"
path_dog_y = "../dog/labels.pt"

labels_cat = torch.load(path_cat_y)
labels_dog = torch.load(path_dog_y)

# print(labels_cat.shape)
# print(labels_dog.shape)

new_labels_cat = torch.full(size=labels_cat.shape, fill_value=0)
new_labels_dog = torch.full(size=labels_dog.shape, fill_value=1)

print(new_labels_cat.shape)
print(new_labels_dog.shape)

new_labels = torch.cat((new_labels_cat, new_labels_dog), dim=0)

print(new_labels.shape)

print(torch.load(labels).shape)

nl = torch.cat((torch.load(labels), new_labels), dim=0)

print(nl.shape)

save = False

if save:
    torch.save(nl, path_to_save)