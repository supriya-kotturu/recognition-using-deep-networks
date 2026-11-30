'''
Bruce A. Maxwell
Assistance from Claude Code (Opus 5.5)

Convert a COCO-style JSON annotation file (e.g., a Darwin export) into an
Ultralytics YOLO detection dataset, splitting train / val / test by DAY.

Version 2 of coco2yolo.py, for the seattle-aquarium-pier and
mcrl-stereo-optiocal data sets.  The difference is the split: every image
is assigned to a time unit, and units are atomic -- all images from one
unit go to the same split.  A unit is a day (the YYYY_MM_DD part of the
timestamp between the 2nd and 3rd '=' of the file name) or, with
--divisions N, one of N equal blocks of whole hours within a day
(N must divide 24: 2 = 12-hour halves, 4 = 6-hour quarters, ...).
Smaller units give finer control over the split sizes.

The val and test sets can be any combination of units, chosen by a
selectable method (--method):

  random         shuffle the units (--seed for repeatability) and add units
                 to test until it has at least --min-test images, then to
                 val until it has at least --min-val images
  chronological  the latest units go to test, the units before them to val
                 (the coco2yolo.py approach, but on unit boundaries)
  coverage       val and test take turns greedily choosing the unit that
                 adds the most classes they are missing; a unit that is the
                 last remaining source of a class in train stays in train,
                 so train always has every class, and train keeps at least
                 --min-train-fraction (default 0.3) of each class's
                 annotations

To add a method, write a function with the same signature as
split_random() and add it to SPLIT_METHODS.

Everything else is the same as coco2yolo.py:
- prints the number of images, annotations, the categories, and the
  number of annotations per category (optionally written to a CSV file)
- crowd annotations (iscrowd=1) are dropped
- --drop removes categories, --rename / --lowercase change category names
- --classes-from uses another dataset's data.yaml class list and numbering
  (requires category_statistics.py in the same directory)
- copies images to <out>/images/{train,val,test}, writes YOLO label files
  to <out>/labels/{train,val,test}, and writes <out>/data.yaml

Usage:
  python3 coco2yolo-v2.py <json file> [--method random|chronological|coverage] [--seed N]
                          [--divisions N] [--min-train-fraction F]
                          [--min-val N] [--min-test N]
                          [--drop NAME] [--rename OLD=NEW] [--lowercase]
                          [--classes-from data.yaml] [--csv file]
                          [--out dir] [--overwrite]
'''

import argparse
import collections
import csv
import json
import os
import random
import re
import shutil
import sys

from category_statistics import load_yaml

# default minimum number of images in the validation and test sets
MIN_VAL_IMAGES = 200
MIN_TEST_IMAGES = 200

# coverage method: minimum fraction of each class's annotations kept in train
MIN_TRAIN_FRACTION = 0.3

TIMESTAMP_RE = re.compile(r"\d{4}_\d{2}_\d{2}_\d{2}_\d{2}_\d{2}")


# ---------------------------------------------------------------------------
# Time stamps
# ---------------------------------------------------------------------------

def get_timestamp(file_name):
    '''Return the timestamp between the 2nd and 3rd '=' of the file name.
    Falls back to the first YYYY_MM_DD_HH_MM_SS pattern if that token
    is not a timestamp.'''
    parts = file_name.split('=')
    if len(parts) > 3 and TIMESTAMP_RE.fullmatch(parts[2]):
        return parts[2]
    m = TIMESTAMP_RE.search(file_name)
    return m.group(0) if m else None


def get_unit(file_name, divisions=1):
    '''Return the time unit an image belongs to: its day (YYYY_MM_DD), or
    with divisions > 1, one of `divisions` equal blocks of hours within the
    day, e.g. "2026_06_25 h12-17" for divisions=4.  Units sort
    chronologically.'''
    ts = get_timestamp(file_name)
    if ts is None:
        return None
    day = ts[:10]
    if divisions == 1:
        return day
    hours = 24 // divisions
    start = (int(ts[11:13]) // hours) * hours
    return "%s h%02d-%02d" % (day, start, start + hours - 1)


# ---------------------------------------------------------------------------
# Split methods
#
# Each method takes
#   units        : list of time units (days or blocks of hours), sorted chronologically
#   counts       : dict unit -> number of images
#   unit_classes : dict unit -> Counter {class index: number of annotations}
#   min_val, min_test : minimum number of images for val and test
#   rng          : a random.Random instance (for methods that need randomness)
# plus any method-specific keyword arguments (see main), and returns
# (val_units, test_units).  All remaining units become train.
# ---------------------------------------------------------------------------

def take_until(candidates, counts, min_images):
    '''Take units from candidates, in order, until at least min_images
    images are collected.  Returns the list of units taken.'''
    taken = []
    total = 0
    for u in candidates:
        if total >= min_images:
            break
        taken.append(u)
        total += counts[u]
    return taken


def split_random(units, counts, unit_classes, min_val, min_test, rng):
    '''Shuffle the units, fill test first, then val.'''
    order = list(units)
    rng.shuffle(order)
    test = take_until(order, counts, min_test)
    val = take_until([u for u in order if u not in test], counts, min_val)
    return val, test


def split_chronological(units, counts, unit_classes, min_val, min_test, rng):
    '''The latest units go to test, the units just before them to val.'''
    newest_first = list(reversed(units))
    test = take_until(newest_first, counts, min_test)
    val = take_until([u for u in newest_first if u not in test], counts, min_val)
    return val, test


def split_coverage(units, counts, unit_classes, min_val, min_test, rng,
                   min_train_fraction=MIN_TRAIN_FRACTION):
    '''Greedy class coverage, with every class guaranteed to stay in train.

    All units start in train.  Val and test take turns (the one furthest
    from its minimum, as a fraction, goes next) choosing one unit at a time
    until both reach their minimums.  A split chooses the eligible unit
    that adds the most classes it does not have yet; ties are broken at
    random (so --seed matters).

    A unit is eligible only if moving it out of train
      - leaves at least one other train unit for every class it contains
        (a unit that is the last remaining source of a class stays in
        train, so a class found in a single unit never appears in val or
        test), and
      - leaves at least min_train_fraction of each of its classes'
        annotations in train.'''
    order = list(units)
    rng.shuffle(order)  # random tie-breaking

    # number of train units containing each class, and annotations per class
    train_sources = collections.Counter(c for u in units for c in unit_classes[u])
    total_anns = collections.Counter()
    for u in units:
        total_anns.update(unit_classes[u])
    train_anns = collections.Counter(total_anns)

    def can_leave_train(u):
        return all(train_sources[c] > 1 and
                   train_anns[c] - n >= min_train_fraction * total_anns[c]
                   for c, n in unit_classes[u].items())

    chosen = {"val": [], "test": []}
    size = {"val": 0, "test": 0}
    have = {"val": set(), "test": set()}
    minimum = {"val": min_val, "test": min_test}
    available = set(units)

    while True:
        open_splits = [s for s in ("test", "val") if size[s] < minimum[s]]
        if not open_splits:
            break
        split = min(open_splits, key=lambda s: size[s] / max(minimum[s], 1))

        eligible = [u for u in order if u in available and can_leave_train(u)]
        if not eligible:
            break  # caller reports that the minimums could not be met
        best = max(eligible, key=lambda u: len(set(unit_classes[u]) - have[split]))

        available.discard(best)
        chosen[split].append(best)
        size[split] += counts[best]
        have[split] |= set(unit_classes[best])
        for c, n in unit_classes[best].items():
            train_sources[c] -= 1
            train_anns[c] -= n

    return chosen["val"], chosen["test"]


SPLIT_METHODS = {
    "random": split_random,
    "chronological": split_chronological,
    "coverage": split_coverage,
}


# ---------------------------------------------------------------------------
# Annotations and categories
# ---------------------------------------------------------------------------

def coco_to_yolo_box(bbox, img_w, img_h):
    '''COCO [x, y, w, h] (top-left, pixels) -> YOLO normalized [xc, yc, w, h].
    The box is clipped to the image.  Returns None for degenerate boxes.'''
    x, y, w, h = bbox
    x0 = max(0.0, x)
    y0 = max(0.0, y)
    x1 = min(float(img_w), x + w)
    y1 = min(float(img_h), y + h)
    if x1 <= x0 or y1 <= y0:
        return None
    return ((x0 + x1) / 2.0 / img_w,
            (y0 + y1) / 2.0 / img_h,
            (x1 - x0) / img_w,
            (y1 - y0) / img_h)


def filter_categories(categories, annotations, args):
    '''Apply --drop, --rename and --lowercase.  Returns (categories,
    annotations) or raises ValueError.'''
    all_names = {c["name"].lower() for c in categories}

    drop = {d.lower() for d in args.drop}
    for d in drop - all_names:
        print("Warning: --drop category '%s' not found" % d)
    dropped_ids = {c["id"] for c in categories if c["name"].lower() in drop}
    if dropped_ids:
        categories = [c for c in categories if c["id"] not in dropped_ids]
        n_before = len(annotations)
        annotations = [a for a in annotations if a["category_id"] not in dropped_ids]
        print("\nDropped categories %s (%d annotations)"
              % (sorted(drop & all_names), n_before - len(annotations)))

    renames = {}
    for r in args.rename:
        old, sep, new = r.partition("=")
        if not sep or not old.strip() or not new.strip():
            raise ValueError("--rename expects OLD=NEW, got '%s'" % r)
        renames[old.strip().lower()] = new.strip()
    for old in set(renames) - all_names:
        print("Warning: --rename category '%s' not found" % old)
    categories = [dict(c, name=renames.get(c["name"].lower(), c["name"])) for c in categories]
    if args.lowercase:
        categories = [dict(c, name=c["name"].lower()) for c in categories]

    dup = [n for n, k in collections.Counter(c["name"].lower() for c in categories).items() if k > 1]
    if dup:
        raise ValueError("duplicate category names after renaming: %s" % dup)
    return categories, annotations


def build_class_list(categories, classes_from):
    '''Return (class_names, cat_index) where cat_index maps COCO category
    id -> YOLO class index.  With classes_from, the class list and numbering
    come from another dataset's data.yaml.'''
    if not classes_from:
        return [c["name"] for c in categories], {c["id"]: i for i, c in enumerate(categories)}

    ref = load_yaml(classes_from)["names"]
    if isinstance(ref, dict):
        ref = [ref[k] for k in sorted(ref, key=int)]
    class_names = list(ref)
    lookup = {n.lower(): i for i, n in enumerate(class_names)}
    cat_index = {}
    for c in categories:
        if c["name"].lower() not in lookup:
            print("Warning: category '%s' is not in %s; appending it as class %d"
                  % (c["name"], classes_from, len(class_names)))
            lookup[c["name"].lower()] = len(class_names)
            class_names.append(c["name"])
        cat_index[c["id"]] = lookup[c["name"].lower()]
    print("\nUsing class list from %s (%d classes)" % (classes_from, len(class_names)))
    return class_names, cat_index


# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------

def write_split(name, ims, out_dir, image_dir, anns_by_image, cat_index):
    '''Copy images and write YOLO label files for one split.  Returns the
    number of degenerate boxes skipped.'''
    img_out = os.path.join(out_dir, "images", name)
    lbl_out = os.path.join(out_dir, "labels", name)
    os.makedirs(img_out)
    os.makedirs(lbl_out)

    n_skipped = 0
    for im in ims:
        # flatten any subdirectories in the file name (e.g., stereo left/right)
        flat = im["file_name"].replace("/", "__").replace("\\", "__")
        shutil.copy2(os.path.join(image_dir, im["file_name"]), os.path.join(img_out, flat))

        lines = []
        for a in anns_by_image[im["id"]]:
            box = coco_to_yolo_box(a["bbox"], im["width"], im["height"])
            if box is None:
                n_skipped += 1
                continue
            lines.append("%d %.6f %.6f %.6f %.6f" % ((cat_index[a["category_id"]],) + box))

        # images without annotations get an empty label file (background images)
        with open(os.path.join(lbl_out, os.path.splitext(flat)[0] + ".txt"), "w") as fp:
            fp.write("\n".join(lines) + ("\n" if lines else ""))
    return n_skipped


def write_yaml(path, out_dir, class_names, json_file, split_info):
    '''Write the Ultralytics data.yaml (names quoted with JSON escaping,
    which is valid YAML).'''
    with open(path, "w") as fp:
        fp.write("# Generated by coco2yolo-v2.py from %s\n" % os.path.abspath(json_file))
        fp.write("# %s\n" % split_info)
        fp.write("path: %s\n" % json.dumps(out_dir))
        fp.write("train: images/train\n")
        fp.write("val: images/val\n")
        fp.write("test: images/test\n\n")
        fp.write("nc: %d\n" % len(class_names))
        fp.write("names:\n")
        for i, n in enumerate(class_names):
            fp.write("  %d: %s\n" % (i, json.dumps(n)))


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main(argv):
    parser = argparse.ArgumentParser(
        description="Convert COCO JSON to an Ultralytics YOLO dataset, splitting by day "
                    "or by blocks of hours within a day")
    parser.add_argument("json_file", help="COCO-format JSON file; images must be in <json dir>/images")
    parser.add_argument("--method", choices=sorted(SPLIT_METHODS), default="random",
                        help="how to choose the val/test days (default %(default)s)")
    parser.add_argument("--seed", type=int, default=None,
                        help="random seed (default: chosen at random and printed)")
    parser.add_argument("--min-train-fraction", type=float, default=MIN_TRAIN_FRACTION,
                        help="coverage method only: minimum fraction of each class's annotations "
                             "that must stay in train (default %(default)s)")
    parser.add_argument("--divisions", type=int, default=1,
                        help="split each day into this many equal blocks of hours; must divide 24 "
                             "(e.g., 2 = half days, 4 = 6-hour quarters) (default %(default)s)")
    parser.add_argument("--min-val", type=int, default=MIN_VAL_IMAGES,
                        help="minimum number of validation images (default %(default)s)")
    parser.add_argument("--min-test", type=int, default=MIN_TEST_IMAGES,
                        help="minimum number of test images (default %(default)s)")
    parser.add_argument("--drop", action="append", default=[], metavar="NAME",
                        help="drop a category and its annotations (case-insensitive, repeatable)")
    parser.add_argument("--rename", action="append", default=[], metavar="OLD=NEW",
                        help="rename a category (case-insensitive match on OLD, repeatable)")
    parser.add_argument("--lowercase", action="store_true",
                        help="convert all category names to lower case")
    parser.add_argument("--classes-from", default=None, metavar="YAML",
                        help="use the class list and numbering from another dataset's data.yaml")
    parser.add_argument("--csv", default=None,
                        help="optional CSV file for category counts (number, category, annotations)")
    parser.add_argument("--out", default=None,
                        help="output dataset directory (default <json dir>/yolo_dataset)")
    parser.add_argument("--overwrite", action="store_true",
                        help="delete the output directory first if it already exists")
    args = parser.parse_args(argv[1:])
    if not 0.0 <= args.min_train_fraction <= 1.0:
        parser.error("--min-train-fraction must be between 0 and 1")
    if args.divisions < 1 or 24 % args.divisions:
        parser.error("--divisions must divide 24 (1, 2, 3, 4, 6, 8, 12, 24)")

    json_dir = os.path.dirname(os.path.abspath(args.json_file))
    image_dir = os.path.join(json_dir, "images")
    out_dir = os.path.abspath(args.out) if args.out else os.path.join(json_dir, "yolo_dataset")

    with open(args.json_file) as fp:
        data = json.load(fp)
    images = data["images"]

    # ---- annotations and categories ----
    annotations = [a for a in data["annotations"] if not a.get("iscrowd", 0)]
    n_crowd = len(data["annotations"]) - len(annotations)
    try:
        categories, annotations = filter_categories(data["categories"], annotations, args)
    except ValueError as e:
        print("Error: %s" % e)
        return 1
    class_names, cat_index = build_class_list(categories, args.classes_from)

    # ---- statistics ----
    print("\nNumber of images     : %d" % len(images))
    print("Number of annotations: %d" % len(annotations))
    if n_crowd:
        print("  (%d crowd annotations dropped, not included in any counts)" % n_crowd)

    class_counts = collections.Counter(cat_index[a["category_id"]] for a in annotations)
    print("\nCategories:")
    for n in class_names:
        print("  %s" % n)

    # number = YOLO class index + 1
    print("\nAnnotations per category:")
    width = max(len(n) for n in class_names)
    for i, n in enumerate(class_names):
        print("  %3d  %-*s  %d" % (i + 1, width, n, class_counts[i]))

    if args.csv:
        with open(args.csv, "w", newline="") as fp:
            writer = csv.writer(fp)
            writer.writerow(["number", "category", "annotations"])
            for i, n in enumerate(class_names):
                writer.writerow([i + 1, n, class_counts[i]])
        print("\nWrote category counts to %s" % args.csv)

    anns_by_image = collections.defaultdict(list)
    for a in annotations:
        anns_by_image[a["image_id"]].append(a)

    # ---- group images into time units (days, or blocks of hours within a day) ----
    by_unit = collections.defaultdict(list)
    for im in images:
        unit = get_unit(im["file_name"], args.divisions)
        if unit is None:
            print("Error: no timestamp found in file name %s" % im["file_name"])
            return 1
        by_unit[unit].append(im)
    units = sorted(by_unit)
    counts = {u: len(by_unit[u]) for u in units}

    # ---- choose the val / test units ----
    seed = args.seed if args.seed is not None else random.randrange(1_000_000)
    rng = random.Random(seed)
    unit_classes = {u: collections.Counter(cat_index[a["category_id"]]
                                           for im in by_unit[u] for a in anns_by_image[im["id"]])
                    for u in units}
    method_options = {}
    if args.method == "coverage":
        method_options["min_train_fraction"] = args.min_train_fraction
    val_units, test_units = SPLIT_METHODS[args.method](units, counts, unit_classes,
                                                       args.min_val, args.min_test, rng,
                                                       **method_options)
    train_units = [u for u in units if u not in val_units and u not in test_units]
    split_units = {"train": train_units, "val": sorted(val_units), "test": sorted(test_units)}

    n_val = sum(counts[u] for u in val_units)
    n_test = sum(counts[u] for u in test_units)
    if n_test < args.min_test or n_val < args.min_val or not train_units:
        print("\nError: not enough time units to satisfy min-val=%d and min-test=%d "
              "while leaving any training data (%d images in %d units)"
              % (args.min_val, args.min_test, len(images), len(units)))
        if args.method == "coverage":
            print("For the coverage method, try a lower --min-train-fraction (currently %g), "
                  "more --divisions, or smaller minimums" % args.min_train_fraction)
        return 1

    split_info = ("method=%s seed=%d divisions=%d min-val=%d min-test=%d"
                  % (args.method, seed, args.divisions, args.min_val, args.min_test))
    if args.method == "coverage":
        split_info += " min-train-fraction=%g" % args.min_train_fraction
    unit_name = "days" if args.divisions == 1 else "units of %d hours" % (24 // args.divisions)
    print("\nSplit by time unit (%d %s), %s:" % (len(units), unit_name, split_info))
    splits = {}
    for name, us in split_units.items():
        splits[name] = [im for u in us for im in by_unit[u]]
        n_ann = sum(len(anns_by_image[im["id"]]) for im in splits[name])
        print("  %-5s: %5d images  %6d annotations  %3d units" % (name, len(splits[name]), n_ann, len(us)))
    for name in ("val", "test"):
        print("  %s units: %s" % (name, ", ".join("%s (%d)" % (u, counts[u]) for u in split_units[name])))

    # classes present in the data but missing from a split
    for name in ("val", "test"):
        present = {cat_index[a["category_id"]] for im in splits[name] for a in anns_by_image[im["id"]]}
        missing = [class_names[i] for i in sorted(class_counts) if i not in present]
        if missing:
            print("  classes missing from %s: %s" % (name, ", ".join(missing)))

    # ---- write the dataset ----
    if os.path.exists(out_dir):
        if not args.overwrite:
            print("\nError: output directory %s exists (use --overwrite)" % out_dir)
            return 1
        shutil.rmtree(out_dir)

    n_skipped = sum(write_split(name, ims, out_dir, image_dir, anns_by_image, cat_index)
                    for name, ims in splits.items())
    if n_skipped:
        print("\nSkipped %d degenerate bounding boxes" % n_skipped)

    yaml_path = os.path.join(out_dir, "data.yaml")
    write_yaml(yaml_path, out_dir, class_names, args.json_file, split_info)

    print("\nWrote dataset to %s" % out_dir)
    print("YAML file: %s" % yaml_path)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
