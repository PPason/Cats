import os

paths = ["../more_images/cat", "../more_images/dog"]
paths_names = ["cats", "dogs"]

for i, path in enumerate(paths):

    print(paths_names[i])

    dir_list = os.listdir(path)

    print(f"all: {len(dir_list)}")

    jpg = 0
    jpeg = 0
    mat = 0
    cat = 0
    png = 0

    for f in dir_list:
        if f.endswith("jpg"):
            jpg += 1
        if f.endswith("png"):
            png += 1
        if f.endswith("mat"):
            mat += 1
        if f.endswith("cat"):
            cat += 1
        if f.endswith("jpeg"):
            jpeg += 1

    print(f"jpg: {jpg}")
    print(f"mat: {mat}")
    print(f"png: {png}")
    print(f"cat: {cat}")
    print(f"jpeg: {jpeg}")