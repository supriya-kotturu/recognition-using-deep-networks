# Supriya Kotturu — Project 5, Extension: is best.pt really better than last.pt, and does the split matter?
# CS 5330 Computer Vision, Fall 2026 — 2026-11-30
#
# Evaluates both saved checkpoints of each training run on train/val/test with the provided
# train_yolo.evaluate(), then writes one tidy CSV and a per-category test comparison.

import argparse
import csv
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from train_yolo import evaluate  # noqa: E402  (provided script; reused so scoring is identical)

RUNS = {  # run label -> (stage directory, dataset yaml)
    "coverage s34": ("outputs/runs/yolo/cov4_s34_yolo11n/stage01",
                     "data/marinesitu/yolo_dataset_cov4_s34/data.yaml"),
    "random s31": ("outputs/runs/yolo/rand4_s31_yolo11n/stage01",
                   "data/marinesitu/yolo_dataset_rand4_s31/data.yaml"),
}


# finds the epoch best.pt came from: Ultralytics 8.4 keeps the epoch with the highest val mAP50-95
# (DetMetrics.fitness weights are [P, R, mAP50, mAP50-95] = [0, 0, 0, 1])
def best_epoch(stage_dir):
    with open(os.path.join(stage_dir, "results.csv")) as f:
        rows = [{k.strip(): v for k, v in r.items()} for r in csv.DictReader(f)]
    best = max(rows, key=lambda r: float(r["metrics/mAP50-95(B)"]))
    return int(best["epoch"]), len(rows)


# evaluates best.pt and last.pt of every run and returns one row per (run, weights, split, class)
def collect(args):
    out = []
    for label, (stage_dir, data_yaml) in RUNS.items():
        if not os.path.exists(os.path.join(stage_dir, "weights", "last.pt")):
            print(f"skipping {label}: no weights in {stage_dir}")
            continue
        epoch, total = best_epoch(stage_dir)
        for which in ("best", "last"):
            weights = os.path.join(stage_dir, "weights", f"{which}.pt")
            names, per_split = evaluate(weights, os.path.abspath(data_yaml), ("train", "val", "test"),
                                        args, os.path.join(stage_dir, f"compare_{which}"))
            for split, scores in per_split.items():
                for cls, sc in scores.items():
                    out.append({"run": label, "weights": which,
                                "epoch": epoch if which == "best" else total,
                                "split": split, "class": cls, "instances": sc["instances"],
                                "mAP50": round(sc["mAP50"], 4), "mAP50-95": round(sc["mAP50-95"], 4)})
    return out


# prints the overall comparison table and writes all rows to CSV
def main(argv):
    # workers=0: on this Windows machine each loader worker reserves GBs of virtual memory for CUDA DLLs
    args = argparse.Namespace(imgsz=960, batch=8, device="0", workers=0)
    rows = collect(args)
    with open("outputs/ext_yolo_weights_comparison.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"\n{'run':<14}{'weights':<8}{'epoch':>6}{'train50':>9}{'val50':>8}{'test50':>8}{'test50-95':>11}")
    for run in RUNS:
        for which in ("best", "last"):
            sel = {r["split"]: r for r in rows if r["run"] == run and r["weights"] == which and r["class"] == "all"}
            if sel:
                print(f"{run:<14}{which:<8}{sel['test']['epoch']:>6}{sel['train']['mAP50']:>9.3f}"
                      f"{sel['val']['mAP50']:>8.3f}{sel['test']['mAP50']:>8.3f}{sel['test']['mAP50-95']:>11.3f}")


if __name__ == "__main__":
    main(sys.argv)
