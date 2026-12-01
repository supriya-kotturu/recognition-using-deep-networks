# Supriya Kotturu — Project 5, Task 3: train the Vision Transformer on MNIST with the default config
# CS 5330 Computer Vision, Fall 2026 — 2026-11-29

import csv
import sys
import time

import matplotlib.pyplot as plt
import torch
from torch.utils.data import DataLoader
from torchvision import datasets

from recognition.data import load_datasets
from recognition.engine import evaluate, train_epoch
from recognition.transformer import NetConfig, NetTransformer


# builds the optimizer named in the config
def build_optimizer(model, config):
    if config.optimizer == "adamw":
        return torch.optim.AdamW(model.parameters(), lr=config.lr, weight_decay=config.weight_decay)
    return torch.optim.SGD(model.parameters(), lr=config.lr, momentum=0.9)


# trains a NetTransformer for config.epochs, evaluating train and test after each epoch
def train_transformer(config, train_set, test_set):
    torch.manual_seed(config.seed)
    model = NetTransformer(config).to(config.device)
    optimizer = build_optimizer(model, config)
    train_loader = DataLoader(train_set, batch_size=config.batch_size, shuffle=True)
    train_eval_loader = DataLoader(train_set, batch_size=1000)
    test_loader = DataLoader(test_set, batch_size=1000)

    rows = []
    for epoch in range(1, config.epochs + 1):
        start = time.time()
        train_epoch(model, train_loader, optimizer, config.device)
        seconds = time.time() - start
        train_loss, train_acc = evaluate(model, train_eval_loader, config.device)
        test_loss, test_acc = evaluate(model, test_loader, config.device)
        rows.append((epoch, train_loss, train_acc, test_loss, test_acc, seconds))
        print(f"epoch {epoch:2d}: train acc {train_acc:.4f}  test acc {test_acc:.4f}  ({seconds:.1f}s)")
    return model, rows


# writes the per-epoch results to a CSV
def save_epoch_log(rows, path="outputs/task3_epochs.csv"):
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["epoch", "train_loss", "train_acc", "test_loss", "test_acc", "train_seconds"])
        writer.writerows(rows)


# plots train and test accuracy per epoch
def plot_accuracy(rows):
    epochs, _, train_acc, _, test_acc, _ = zip(*rows)
    plt.figure()
    plt.plot(epochs, train_acc, "o-", color="blue", label="Train accuracy")
    plt.plot(epochs, test_acc, "o-", color="orange", label="Test accuracy")
    plt.xlabel("epoch")
    plt.ylabel("accuracy")
    plt.title("Vision Transformer on MNIST (default config)")
    plt.legend()
    plt.savefig("outputs/figures/task3_accuracy.png", dpi=150, bbox_inches="tight")
    plt.show()


# trains the transformer with the template's default settings and saves results and weights
def main(argv):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    config = NetConfig(device=device)
    train_set, test_set = load_datasets(datasets.MNIST)

    model, rows = train_transformer(config, train_set, test_set)
    torch.save(model.state_dict(), "models/mnist_transformer.pth")
    save_epoch_log(rows)

    best = max(rows, key=lambda r: r[4])
    print(config.config_string + f"{rows[-1][4]:.4f},{best[0]}")
    plot_accuracy(rows)


if __name__ == "__main__":
    main(sys.argv)
