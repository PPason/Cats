import os

path = "../images"
dir_list = os.listdir(path)

print(f"all: {len(dir_list)}")

jpg = 0
mat = 0
jpeg = 0
png = 0

for f in dir_list:
    if f.endswith("jpg"):
        jpg += 1
    if f.endswith("mat"):
        mat += 1
    if f.endswith("jpeg"):
        jpeg += 1
    if f.endswith("png"):
        png += 1

print(f"jpg: {jpg}")
print(f"mat: {mat}")
print(f"png: {png}")
print(f"jpeg: {jpeg}")

races = {}

for f in dir_list:
    dot_index = f.rfind("_")
    race = f[:dot_index]

    if race in races:
        races[race] += 1
    else:
        races[race] = 1

print(races)

dogs = ["american_bulldog", "american_pit_bull_terrier", "basset_hound", "beagle", "boxer",
        "chihuahua", "english_cocker_spaniel", "english_setter", "german_shorthaired",
        "great_pyrenees", "havanese", "japanese_chin", "keeshond", "leonberger",
        "miniature_pinscher", "newfoundland", "pomeranian", "pug", "saint_bernard",
        "samoyed", "scottish_terrier", "shiba_inu", "staffordshire_bull_terrier",
        "wheaten_terrier", "yorkshire_terrier"]

n_cats = 0
n_dogs = 0

for race in races:
    if race in dogs:
        n_dogs += races[race]
    else:
        n_cats += races[race]

print(f"n_cats: {n_cats}")
print(f"n_dogs: {n_dogs}")