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
print(f"jpeg: {jpeg}")
print(f"png: {png}")

races = {}

for f in dir_list:
    dot_index = f.rfind("_")
    race = f[:dot_index]

    if race in races:
        races[race] += 1
    else:
        races[race] = 1

print(races)

cats = ["Abyssinian", "Bengal", "Birman", "Bombay", "British_Shorthair", "Egyptian_Mau", "Maine_Coon", "Persian", "Ragdoll", "Russian_Blue", "Siamese", "Sphynx"]

n_cats = 0
n_dogs = 0

for race in races:
    if race in cats:
        n_cats += races[race]
    else:
        n_dogs += races[race]

print(f"n_cats: {n_cats}")
print(f"n_dogs: {n_dogs}")