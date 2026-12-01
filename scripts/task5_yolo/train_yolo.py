'''
Bruce A. Maxwell
Assistance from Claude Code (Opus 5.5)

Train (fine-tune) a pre-trained Ultralytics YOLO model on a dataset YAML
file, then report per-category scores on the train, val, and test sets.

Training is done in stages so a model can be trained N epochs at a time:

  runs/<name>/stage01/        first run of this script
  runs/<name>/stage02/        second run, with --continue
  ...
  runs/<name>/history.csv     one line per stage: epochs, settings, scores

Each stage directory is a normal Ultralytics run directory (weights/best.pt,
weights/last.pt, results.csv, plots) plus scores.csv, the per-category
scores on each split.

--continue starts a new stage from the previous stage's weights/last.pt.
Note: this is not Ultralytics' resume=True, which only finishes an
interrupted run up to its original number of epochs.  A continued stage is
a new training run that starts from the previous weights: the optimizer
state and learning-rate schedule restart (warmup is turned off), so the
learning rate decays over each stage rather than once over all epochs.

Usage:
  python3 train_yolo.py <data.yaml> [--model yolo26n.pt] [--imgsz 960]
                        [--epochs 10] [--batch 8] [--close-mosaic 10] [--continue]
                        [--name NAME] [--project runs] [--device mps]
                        [--eval-weights best|last] [--workers 8]
'''

import argparse
import csv
import glob
import os
import sys

import torch
from ultralytics import YOLO

SPLITS = ("train", "val", "test")

DEFAULT_IMGSZ = 960       # half the width of the seattle-aquarium-pier images (1920)
DEFAULT_EPOCHS = 10
DEFAULT_BATCH = 8
DEFAULT_MODEL = "yolo26n.pt"


def default_device():
    '''CUDA if available, then Apple Silicon (MPS), else CPU.'''
    if torch.cuda.is_available():
        return "0"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def default_name(yaml_file, model):
    '''<dataset directory>_<model>, e.g. seattle-aquarium-pier_yolo26n.
    The dataset directory is the one containing the yolo_dataset directory
    when the YAML is in one, otherwise the directory of the YAML file.'''
    yaml_dir = os.path.dirname(os.path.abspath(yaml_file))
    if os.path.basename(yaml_dir) == "yolo_dataset":
        yaml_dir = os.path.dirname(yaml_dir)
    model_stem = os.path.splitext(os.path.basename(model))[0]
    return "%s_%s" % (os.path.basename(yaml_dir), model_stem)


def existing_stages(run_dir):
    '''Return the sorted list of stage directories that have a last.pt.'''
    stages = sorted(glob.glob(os.path.join(run_dir, "stage[0-9][0-9]")))
    return [s for s in stages if os.path.exists(os.path.join(s, "weights", "last.pt"))]


def read_history(run_dir):
    path = os.path.join(run_dir, "history.csv")
    if not os.path.exists(path):
        return []
    with open(path) as fp:
        return list(csv.DictReader(fp))


def append_history(run_dir, row):
    path = os.path.join(run_dir, "history.csv")
    new = not os.path.exists(path)
    with open(path, "a", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=list(row.keys()))
        if new:
            writer.writeheader()
        writer.writerow(row)


def evaluate(weights, data_yaml, splits, args, stage_dir):
    '''Run model.val() on each split.  Returns (names, per_split) where
    per_split[split] = {"all": {...}, class name: {...}} with keys
    images, instances, P, R, mAP50, mAP50-95.  Classes with no instances
    in a split are absent from that split's dict.'''
    model = YOLO(weights)
    per_split = {}
    names = None
    for split in splits:
        print("\n==== Evaluating %s on the %s set ====" % (os.path.basename(weights), split))
        m = model.val(data=data_yaml, split=split, imgsz=args.imgsz, batch=args.batch,
                      device=args.device, workers=args.workers, plots=False,
                      project=stage_dir, name="eval_%s" % split, exist_ok=True)
        names = m.names
        p, r, map50, map5095 = m.mean_results()
        scores = {"all": {"images": None,  # per-class image counts overlap, so no total
                          "instances": int(sum(m.nt_per_class)),
                          "P": p, "R": r, "mAP50": map50, "mAP50-95": map5095}}
        for i, c in enumerate(m.ap_class_index):
            cp, cr, c50, c5095 = m.class_result(i)
            scores[names[c]] = {"images": int(m.nt_per_image[c]),
                                "instances": int(m.nt_per_class[c]),
                                "P": cp, "R": cr, "mAP50": c50, "mAP50-95": c5095}
        per_split[split] = scores
    return names, per_split


def print_scores(names, per_split):
    '''Table: one row per class, instances / mAP50 / mAP50-95 per split.'''
    splits = list(per_split)
    rows = ["all"] + [names[i] for i in sorted(names)]
    width = max(len(r) for r in rows)
    head1 = " " * width + "".join("  %-22s" % s for s in splits)
    head2 = "%-*s" % (width, "class") + "".join("  %6s %7s %7s" % ("inst", "mAP50", "50-95") for _ in splits)
    print("\n" + head1)
    print(head2)
    print("-" * len(head2))
    for r in rows:
        line = "%-*s" % (width, r)
        for s in splits:
            sc = per_split[s].get(r)
            if sc is None:
                line += "  %6s %7s %7s" % ("0", "-", "-")
            else:
                line += "  %6d %7.3f %7.3f" % (sc["instances"], sc["mAP50"], sc["mAP50-95"])
        print(line)
        if r == "all":
            print("-" * len(head2))


def write_scores(path, names, per_split):
    with open(path, "w", newline="") as fp:
        writer = csv.writer(fp)
        writer.writerow(["split", "class", "images", "instances", "P", "R", "mAP50", "mAP50-95"])
        for s, scores in per_split.items():
            for r in ["all"] + [names[i] for i in sorted(names)]:
                sc = scores.get(r)
                if sc is None:
                    writer.writerow([s, r, 0, 0, "", "", "", ""])
                else:
                    writer.writerow([s, r, "" if sc["images"] is None else sc["images"], sc["instances"]]
                                    + ["%.5f" % sc[k] for k in ("P", "R", "mAP50", "mAP50-95")])


def main(argv):
    parser = argparse.ArgumentParser(description="Train a pre-trained Ultralytics YOLO model and "
                                                 "report per-category train/val/test scores")
    parser.add_argument("data", help="dataset YAML file")
    parser.add_argument("--model", default=DEFAULT_MODEL,
                        help="pre-trained model to start from (default %(default)s)")
    parser.add_argument("--imgsz", type=int, default=DEFAULT_IMGSZ,
                        help="training/eval image size, long side in pixels (default %(default)s)")
    parser.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS,
                        help="epochs to train in this stage (default %(default)s)")
    parser.add_argument("--batch", type=int, default=DEFAULT_BATCH,
                        help="batch size (default %(default)s)")
    parser.add_argument("--close-mosaic", type=int, default=10,
                        help="turn off mosaic augmentation for the last N epochs of the stage "
                             "(Ultralytics default %(default)s; with 10-epoch stages this means no "
                             "mosaic at all -- try 2 or 3)")
    parser.add_argument("--continue", dest="cont", action="store_true",
                        help="continue from the last.pt of the latest stage of this run")
    parser.add_argument("--name", default=None,
                        help="run name (default <dataset>_<model>, e.g. seattle-aquarium-pier_yolo26n)")
    parser.add_argument("--project", default="runs", help="directory for all runs (default %(default)s)")
    parser.add_argument("--device", default=None,
                        help="device: 0 (CUDA), mps, or cpu (default: best available)")
    parser.add_argument("--workers", type=int, default=8, help="data loader workers (default %(default)s)")
    parser.add_argument("--eval-weights", choices=("best", "last"), default="best",
                        help="weights to evaluate after training (default %(default)s)")
    args = parser.parse_args(argv[1:])

    args.device = args.device or default_device()
    data_yaml = os.path.abspath(args.data)
    name = args.name or default_name(args.data, args.model)
    run_dir = os.path.join(os.path.abspath(args.project), name)

    stages = existing_stages(run_dir)
    history = read_history(run_dir)
    if args.cont:
        if not stages:
            print("Error: --continue but no previous stage with weights/last.pt in %s" % run_dir)
            return 1
        start_weights = os.path.join(stages[-1], "weights", "last.pt")
        prev_epochs = int(history[-1]["total_epochs"]) if history else 0
    else:
        if stages:
            print("Error: %s already has %d stage(s); use --continue to keep training it, "
                  "or --name for a new run" % (run_dir, len(stages)))
            return 1
        start_weights = args.model
        prev_epochs = 0

    stage = "stage%02d" % (len(stages) + 1)
    stage_dir = os.path.join(run_dir, stage)
    print("\nRun %s, %s: starting from %s" % (run_dir, stage, start_weights))
    print("Epochs %d (total after this stage %d), imgsz %d, batch %d, device %s"
          % (args.epochs, prev_epochs + args.epochs, args.imgsz, args.batch, args.device))

    # ---- train ----
    model = YOLO(start_weights)
    train_args = dict(data=data_yaml, epochs=args.epochs, imgsz=args.imgsz, batch=args.batch,
                      device=args.device, workers=args.workers, close_mosaic=args.close_mosaic,
                      project=run_dir, name=stage, exist_ok=False)
    if args.cont:
        train_args["warmup_epochs"] = 0  # weights are already trained; no warmup needed
    model.train(**train_args)

    # ---- evaluate on every split in the YAML ----
    from ultralytics.utils import YAML
    data = YAML.load(data_yaml)
    splits = [s for s in SPLITS if data.get(s)]
    weights = os.path.join(stage_dir, "weights", "%s.pt" % args.eval_weights)
    names, per_split = evaluate(weights, data_yaml, splits, args, stage_dir)

    print("\nScores for %s (%s.pt, %d total epochs)" % (stage, args.eval_weights, prev_epochs + args.epochs))
    print_scores(names, per_split)
    scores_path = os.path.join(stage_dir, "scores.csv")
    write_scores(scores_path, names, per_split)

    row = {"stage": stage, "start_weights": start_weights, "epochs": args.epochs,
           "total_epochs": prev_epochs + args.epochs, "imgsz": args.imgsz, "batch": args.batch,
           "close_mosaic": args.close_mosaic, "eval_weights": args.eval_weights}
    for s in splits:
        row["%s_mAP50" % s] = "%.5f" % per_split[s]["all"]["mAP50"]
        row["%s_mAP50-95" % s] = "%.5f" % per_split[s]["all"]["mAP50-95"]
    append_history(run_dir, row)

    print("\nPer-category scores: %s" % scores_path)
    print("Run history:         %s" % os.path.join(run_dir, "history.csv"))
    print("Continue training:   python3 %s %s --continue --name %s --project %s"
          % (os.path.basename(argv[0]), args.data, name, args.project))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
