# Supriya Kotturu — Project 5, Task 4: automated round-robin sweep of CNN settings on Fashion MNIST
# CS 5330 Computer Vision, Fall 2026 — 2026-11-29

import csv
import sys
import time

import matplotlib.pyplot as plt
import torch
from torchvision import datasets

from recognition.data import TensorBatches, load_tensors
from recognition.engine import evaluate, train_epoch
from recognition.models import ConfigurableCNN

EPOCHS = 3
ROUNDS = 2
# (train, val, test) sizes. "50-10-10" keeps the official test set; "30-10-30" pools all 70k
# images and re-splits them, trading training data for a larger (less noisy) test set
SPLITS = {"50-10-10": (50_000, 10_000, 10_000), "30-10-30": (30_000, 10_000, 30_000)}
BASELINE = {"filters": (10, 20), "dropout": 0.5, "fc_nodes": 50, "batch_size": 64,
            "activation": "relu", "output_head": "none"}
# swept round-robin; output_head is tested once at the end on the best config
DIMENSIONS = {
    "filters": [(5, 10), (10, 20), (20, 40), (32, 64), (64, 128)],
    "dropout": [0.0, 0.1, 0.25, 0.5, 0.7],
    "fc_nodes": [25, 50, 100, 200, 400],
    "batch_size": [16, 32, 64, 128, 256],
    "activation": ["relu", "sigmoid", "tanh", "gelu", "leaky_relu"],
}
OUTPUT_HEADS = ["none", "relu", "sigmoid"]


# builds train/val/test tensors for the named split (selection uses val so the test set stays unseen)
def load_splits(device, split_name):
    n_train, n_val, n_test = SPLITS[split_name]
    train_x, train_y = load_tensors(datasets.FashionMNIST, train=True, device=device)
    test_x, test_y = load_tensors(datasets.FashionMNIST, train=False, device=device)
    gen = torch.Generator().manual_seed(0)
    if split_name == "50-10-10":
        order = torch.randperm(len(train_y), generator=gen).to(device)
        val_idx, tr_idx = order[:n_val], order[n_val:]
        return (train_x[tr_idx], train_y[tr_idx]), (train_x[val_idx], train_y[val_idx]), (test_x, test_y)
    images, labels = torch.cat([train_x, test_x]), torch.cat([train_y, test_y])
    order = torch.randperm(len(labels), generator=gen).to(device)
    tr_idx, val_idx, te_idx = order[:n_train], order[n_train:n_train + n_val], order[n_train + n_val:]
    return tuple((images[i], labels[i]) for i in (tr_idx, val_idx, te_idx))


# trains one configuration for EPOCHS and returns its metrics
def run_config(cfg, splits, device):
    (train_x, train_y), (val_x, val_y), (test_x, test_y) = splits
    torch.manual_seed(0)
    model = ConfigurableCNN(*cfg["filters"], dropout=cfg["dropout"], fc_nodes=cfg["fc_nodes"],
                            activation=cfg["activation"], output_head=cfg["output_head"]).to(device)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01, momentum=0.5)
    train_loader = TensorBatches(train_x, train_y, cfg["batch_size"], shuffle=True)

    torch.cuda.synchronize() if device == "cuda" else None
    start = time.time()
    for _ in range(EPOCHS):
        train_epoch(model, train_loader, optimizer, device)
    torch.cuda.synchronize() if device == "cuda" else None
    seconds = time.time() - start

    _, train_acc = evaluate(model, TensorBatches(train_x, train_y, 2000, False), device)
    _, val_acc = evaluate(model, TensorBatches(val_x, val_y, 2000, False), device)
    _, test_acc = evaluate(model, TensorBatches(test_x, test_y, 2000, False), device)
    params = sum(p.numel() for p in model.parameters())
    return {"train_acc": train_acc, "val_acc": val_acc, "test_acc": test_acc,
            "seconds_per_epoch": seconds / EPOCHS, "params": params}


# hashable key so a config already trained is not trained again
def config_key(cfg):
    return tuple(sorted(cfg.items()))


# sweeps each dimension in turn holding the others at their best value, for ROUNDS rounds
def round_robin(splits, device):
    best = dict(BASELINE)
    cache, rows = {}, []

    # trains a config once (cached) and records it as a row for this round and swept dimension
    def evaluate_cfg(cfg, round_no, swept):
        key = config_key(cfg)
        if key not in cache:
            cache[key] = run_config(cfg, splits, device)
            row = {"run": len(cache), "round": round_no, "swept": swept, **cfg, **cache[key]}
            rows.append(row)
            print(f"[{row['run']:3d}] r{round_no} {swept:<11} {cfg[swept]!s:<10} "
                  f"val {row['val_acc']:.4f} test {row['test_acc']:.4f} {row['seconds_per_epoch']:.1f}s/ep")
        return cache[key]

    for round_no in range(1, ROUNDS + 1):
        for dim, values in DIMENSIONS.items():
            scores = {}
            for value in values:
                cfg = {**best, dim: value}
                scores[value] = evaluate_cfg(cfg, round_no, dim)["val_acc"]
            best[dim] = max(scores, key=scores.get)
            print(f"    -> best {dim} = {best[dim]}")

    for head in OUTPUT_HEADS:
        evaluate_cfg({**best, "output_head": head}, ROUNDS + 1, "output_head")
    return best, rows


# writes every run to a CSV
def save_results(rows, path):
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


# for each dimension, plots val accuracy and seconds/epoch against its values (round-1 sweep)
def plot_dimensions(rows, path):
    dims = list(DIMENSIONS) + ["output_head"]
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    for ax, dim in zip(axes.flat, dims):
        swept = [r for r in rows if r["swept"] == dim]
        first_round = min(r["round"] for r in swept)
        template = next(r for r in swept if r["round"] == first_round)
        # the sweep's starting config was trained earlier (and cached), so it is not tagged with this
        # dimension; collect every run that matches the template on all other settings
        others = [k for k in BASELINE if k != dim]
        sweep = [r for r in rows if all(str(r[k]) == str(template[k]) for k in others)]
        order = [str(v) for v in (DIMENSIONS.get(dim) or OUTPUT_HEADS)]
        sweep.sort(key=lambda r: order.index(str(r[dim])))
        labels = [str(r[dim]) for r in sweep]
        accs = [float(r["val_acc"]) for r in sweep]
        ax.bar(labels, accs, color="steelblue")
        ax.set_ylim(min(accs) - 0.02, max(accs) + 0.01)
        ax.set_title(f"{dim} (round {first_round})")
        ax.set_ylabel("val accuracy")
        ax.tick_params(axis="x", rotation=30)
        twin = ax.twinx()
        twin.plot(labels, [float(r["seconds_per_epoch"]) for r in sweep], "o-", color="darkorange")
        twin.set_ylim(0, None)
        twin.set_ylabel("seconds / epoch", color="darkorange")
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.show()


# runs the sweep for one split (argv[1], default 50-10-10), prints the best config, saves CSV and plots
def main(argv):
    split_name = argv[1] if len(argv) > 1 else "50-10-10"
    if "--plot-only" in argv:  # redraw from a saved CSV without retraining
        with open(f"outputs/task4_results_{split_name}.csv") as f:
            rows = [{**r, "round": int(r["round"])} for r in csv.DictReader(f)]
        plot_dimensions(rows, f"outputs/figures/task4_dimensions_{split_name}.png")
        return
    device = "cuda" if torch.cuda.is_available() else "cpu"
    splits = load_splits(device, split_name)
    print(f"split {split_name}: " + ", ".join(f"{n} {len(s[1])}" for n, s in zip(("train", "val", "test"), splits)))
    best, rows = round_robin(splits, device)
    save_results(rows, f"outputs/task4_results_{split_name}.csv")
    final = next(r for r in rows if config_key({k: r[k] for k in BASELINE}) == config_key(best))
    print(f"\n{len(rows)} configurations trained. Best: {best}")
    print(f"best config  val {final['val_acc']:.4f}  test {final['test_acc']:.4f}")
    plot_dimensions(rows, f"outputs/figures/task4_dimensions_{split_name}.png")


if __name__ == "__main__":
    main(sys.argv)
