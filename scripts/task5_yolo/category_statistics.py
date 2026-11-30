'''
Bruce A. Maxwell
Assistance from Claude Code (Opus 5.5)

Read an Ultralytics YOLO dataset YAML file and report, for each category,
the number of annotations in the train / val / test sets.

Label files are found the way Ultralytics finds them: for each image
directory .../images/<split>, labels are in .../labels/<split>.

Usage:
  python3 category_statistics.py <data.yaml> [--csv file]
'''

import argparse
import collections
import csv
import json
import os
import sys

SPLITS = ("train", "val", "test")
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def parse_simple_yaml(text):
    '''Minimal parser for the YAML written by coco2yolo.py (used only if
    PyYAML is not installed): top-level "key: value" lines plus an
    indented "names:" block of "index: name" lines.'''
    data = {}
    current = None
    for line in text.splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        key, _, value = line.strip().partition(":")
        value = value.strip()
        if value.startswith('"'):
            value = json.loads(value)
        if line[0] in " \t" and current is not None:
            data[current][int(key) if key.isdigit() else key] = value
        elif value == "":
            current = key
            data[key] = {}
        else:
            current = None
            data[key] = value
    return data


def load_yaml(path):
    with open(path) as fp:
        text = fp.read()
    try:
        import yaml
        return yaml.safe_load(text)
    except ImportError:
        return parse_simple_yaml(text)


def label_files_for(entry, root):
    '''Return the label files for one split entry (a directory, a .txt file
    listing images, or a list of either).'''
    entries = entry if isinstance(entry, list) else [entry]
    image_paths = []
    for e in entries:
        # normpath: on Windows "images/train" joined to a backslash root leaves mixed separators,
        # so the "\images\" -> "\labels\" swap below never matched and every count was 0
        p = os.path.normpath(e if os.path.isabs(e) else os.path.join(root, e))
        if os.path.isdir(p):
            for dirpath, _, files in os.walk(p):
                image_paths += [os.path.join(dirpath, f) for f in files
                                if os.path.splitext(f)[1].lower() in IMAGE_EXTS]
        elif os.path.isfile(p) and p.endswith(".txt"):
            with open(p) as fp:
                for line in fp:
                    line = line.strip()
                    if line:
                        image_paths.append(line if os.path.isabs(line)
                                           else os.path.join(os.path.dirname(p), line))
        else:
            print("Warning: %s not found" % p)

    # same rule as Ultralytics: replace the last /images/ with /labels/, extension with .txt
    sa, sb = os.sep + "images" + os.sep, os.sep + "labels" + os.sep
    return [os.path.splitext(sb.join(ip.rsplit(sa, 1)))[0] + ".txt" for ip in image_paths]


def main(argv):
    parser = argparse.ArgumentParser(description="Per-category annotation counts for a YOLO dataset")
    parser.add_argument("yaml_file", help="Ultralytics dataset YAML file")
    parser.add_argument("--csv", default=None,
                        help="optional CSV file (number, category, train, val, test, total)")
    args = parser.parse_args(argv[1:])

    data = load_yaml(args.yaml_file)
    yaml_dir = os.path.dirname(os.path.abspath(args.yaml_file))
    root = data.get("path") or yaml_dir
    if not os.path.isabs(root):
        root = os.path.join(yaml_dir, root)

    names = data["names"]
    if isinstance(names, list):
        names = dict(enumerate(names))
    names = {int(k): v for k, v in names.items()}

    counts = {s: collections.Counter() for s in SPLITS}
    n_images = {s: 0 for s in SPLITS}
    splits = [s for s in SPLITS if data.get(s)]

    for s in splits:
        label_files = label_files_for(data[s], root)
        n_images[s] = len(label_files)
        for lf in label_files:
            if not os.path.exists(lf):  # no label file = background image
                continue
            with open(lf) as fp:
                for line in fp:
                    parts = line.split()
                    if parts:
                        counts[s][int(parts[0])] += 1

    unknown = set().union(*(counts[s].keys() for s in splits)) - set(names)
    if unknown:
        print("Warning: label files use class ids not in names: %s" % sorted(unknown))

    # ---- table ----
    width = max(len("annotations"), max(len(n) for n in names.values()))
    header = "%4s  %-*s" % ("num", width, "category") + "".join("%8s" % s for s in splits) + "%8s" % "total"
    print("\n" + header)
    print("-" * len(header))
    rows = []
    for i in sorted(names):
        row = [counts[s][i] for s in splits]
        rows.append([i + 1, names[i]] + row + [sum(row)])
        print("%4d  %-*s" % (i + 1, width, names[i]) + "".join("%8d" % c for c in row) + "%8d" % sum(row))
    print("-" * len(header))
    totals = [sum(counts[s].values()) for s in splits]
    print("%4s  %-*s" % ("", width, "annotations") + "".join("%8d" % c for c in totals) + "%8d" % sum(totals))
    imgs = [n_images[s] for s in splits]
    print("%4s  %-*s" % ("", width, "images") + "".join("%8d" % c for c in imgs) + "%8d" % sum(imgs))

    missing = [names[i] for i in sorted(names) if any(counts[s][i] == 0 for s in splits)]
    if missing:
        print("\n%d categories have no annotations in at least one split:" % len(missing))
        for i in sorted(names):
            zero = [s for s in splits if counts[s][i] == 0]
            if zero:
                print("  %-*s  missing from %s" % (width, names[i], ", ".join(zero)))

    if args.csv:
        with open(args.csv, "w", newline="") as fp:
            writer = csv.writer(fp)
            writer.writerow(["number", "category"] + list(splits) + ["total"])
            writer.writerows(rows)
        print("\nWrote %s" % args.csv)

    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
