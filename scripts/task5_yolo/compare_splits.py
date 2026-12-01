# Supriya Kotturu — Project 5, Task 5A: compare split methods before building a YOLO dataset
# CS 5330 Computer Vision, Fall 2026 — 2026-11-30
#
# Reuses the split functions from the provided coco2yolo-v2.py but only counts annotations per
# split instead of copying images, so many method/divisions/seed combinations can be compared quickly.

import collections
import csv
import importlib.util
import json
import os
import random
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)  # coco2yolo-v2 imports category_statistics from its own directory
spec = importlib.util.spec_from_file_location("coco2yolo", os.path.join(HERE, "coco2yolo-v2.py"))
coco2yolo = importlib.util.module_from_spec(spec)
spec.loader.exec_module(coco2yolo)

JSON_FILE = "data/marinesitu/output.json"
CONFIGS = [(m, d, s) for m in ("random", "coverage") for d in (1, 4) for s in (1, 2, 3)] + \
          [("chronological", d, 0) for d in (1, 4)]
MIN_USEFUL = 10  # a class with fewer val/test annotations than this gives an essentially random score


# groups images into time units and counts annotations per class in each unit
def load_units(json_file, divisions):
    data = json.load(open(json_file))
    names = {c["id"]: c["name"] for c in data["categories"]}
    anns = collections.defaultdict(list)
    for a in data["annotations"]:
        if not a.get("iscrowd", 0):
            anns[a["image_id"]].append(names[a["category_id"]])
    by_unit = collections.defaultdict(list)
    for im in data["images"]:
        by_unit[coco2yolo.get_unit(im["file_name"], divisions)].append(im["id"])
    units = sorted(by_unit)
    counts = {u: len(by_unit[u]) for u in units}
    unit_classes = {u: collections.Counter(c for i in by_unit[u] for c in anns[i]) for u in units}
    return units, counts, unit_classes, sorted(set(names.values()))


# runs one split method and returns per-split image counts and per-class annotation counts
def run_split(method, divisions, seed):
    units, counts, unit_classes, classes = load_units(JSON_FILE, divisions)
    val, test = coco2yolo.SPLIT_METHODS[method](units, counts, unit_classes, 200, 200, random.Random(seed))
    groups = {"train": [u for u in units if u not in val and u not in test], "val": val, "test": test}
    images = {s: sum(counts[u] for u in us) for s, us in groups.items()}
    per_class = {s: sum((unit_classes[u] for u in us), collections.Counter()) for s, us in groups.items()}
    return images, per_class, classes


# summarises one split: sizes, classes covered, and classes with enough examples to score
def summarise(method, divisions, seed):
    images, per_class, classes = run_split(method, divisions, seed)
    row = {"method": method, "divisions": divisions, "seed": seed}
    for s in ("train", "val", "test"):
        row[f"{s}_images"] = images[s]
        row[f"{s}_anns"] = sum(per_class[s].values())
    for s in ("val", "test"):
        row[f"{s}_classes"] = sum(per_class[s][c] > 0 for c in classes)
        row[f"{s}_useful"] = sum(per_class[s][c] >= MIN_USEFUL for c in classes)
    row["train_classes"] = sum(per_class["train"][c] > 0 for c in classes)
    row["min_train_frac"] = round(min(per_class["train"][c] / sum(per_class[s][c] for s in per_class)
                                      for c in classes), 2)
    return row, per_class, classes


# prints the comparison table and writes it, plus per-class counts for every config, to CSV
def main(argv):
    rows, detail = [], []
    for method, divisions, seed in CONFIGS:
        row, per_class, classes = summarise(method, divisions, seed)
        rows.append(row)
        for c in classes:
            detail.append({"method": method, "divisions": divisions, "seed": seed, "class": c,
                           **{s: per_class[s][c] for s in ("train", "val", "test")}})

    cols = ["method", "divisions", "seed", "train_images", "val_images", "test_images",
            "val_anns", "test_anns", "train_classes", "val_classes", "test_classes",
            "val_useful", "test_useful", "min_train_frac"]
    print(" ".join(f"{c:>14}" for c in cols))
    for r in rows:
        print(" ".join(f"{str(r[c]):>14}" for c in cols))

    os.makedirs("outputs", exist_ok=True)
    for path, table in (("outputs/task5_split_comparison.csv", rows), ("outputs/task5_split_per_class.csv", detail)):
        with open(path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(table[0].keys()))
            writer.writeheader()
            writer.writerows(table)


if __name__ == "__main__":
    main(sys.argv)
