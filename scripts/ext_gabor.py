# Supriya Kotturu — Project 5, Extension: replace conv1 with a fixed Gabor filter bank and retrain the rest
# CS 5330 Computer Vision, Fall 2026 — 2026-11-30
#
# Question: how much of the CNN's accuracy depends on *learning* the first layer? Gabor filters are
# hand-designed oriented edge/line detectors (a classic model of V1 simple cells); Task 2 showed the
# learned conv1 filters look roughly like oriented edge detectors too.

import csv
import sys

import cv2
import matplotlib.pyplot as plt
import numpy as np
import torch
from torchvision import datasets

from recognition.data import load_datasets
from recognition.models import NeuralNetwork
from task1_train import train_network

ORIENTATIONS = np.deg2rad([0, 36, 72, 108, 144])
PHASES = [0, np.pi / 2]  # even (line/bar detector) and odd (edge detector)


# builds 10 zero-mean 5x5 Gabor kernels (5 orientations x 2 phases), scaled to the learned filters' norm
def gabor_bank(target_norm):
    kernels = []
    for psi in PHASES:
        for theta in ORIENTATIONS:
            k = cv2.getGaborKernel((5, 5), sigma=1.5, theta=theta, lambd=4.0, gamma=0.6, psi=psi)
            k = k - k.mean()  # no response to flat regions, like an edge/line detector
            kernels.append(k / np.linalg.norm(k) * target_norm)
    return torch.tensor(np.stack(kernels), dtype=torch.float32).unsqueeze(1)  # [10, 1, 5, 5]


# makes a NeuralNetwork whose conv1 is the Gabor bank, frozen (weights and bias get no gradient)
def gabor_network(target_norm):
    model = NeuralNetwork()
    with torch.no_grad():
        model.conv1.weight.copy_(gabor_bank(target_norm))
        model.conv1.bias.zero_()
    model.conv1.weight.requires_grad_(False)
    model.conv1.bias.requires_grad_(False)
    return model


# reads the learned-filter baseline's per-epoch accuracy written by Task 1
def load_baseline(path="outputs/task1c_epochs.csv"):
    with open(path) as f:
        return [(int(r["epoch"]), float(r["train_acc"]), float(r["test_acc"])) for r in csv.DictReader(f)]


# plots the Gabor bank next to each filter's response on the first training image
def plot_bank(weights, image):
    plt.figure(figsize=(10, 4.5))
    for i in range(10):
        k = weights[i, 0].numpy()
        plt.subplot(4, 10, i + 1 if i < 5 else i + 6)
        plt.imshow(k, cmap="gray")
        plt.title(f"{'even' if i < 5 else 'odd'} {int(np.rad2deg(ORIENTATIONS[i % 5]))}°", fontsize=8)
        plt.xticks([]); plt.yticks([])
        plt.subplot(4, 10, i + 6 if i < 5 else i + 11)
        plt.imshow(cv2.filter2D(image, -1, k), cmap="gray")
        plt.xticks([]); plt.yticks([])
    plt.tight_layout()
    plt.savefig("outputs/figures/ext_gabor_filters.png", dpi=150, bbox_inches="tight")


# plots test accuracy per epoch for learned vs fixed-Gabor conv1
def plot_comparison(baseline, gabor_rows):
    plt.figure()
    plt.plot([b[0] for b in baseline], [b[2] for b in baseline], "o-", color="blue", label="learned conv1 (Task 1)")
    plt.plot([g[0] for g in gabor_rows], [g[5] for g in gabor_rows], "o-", color="orange", label="fixed Gabor conv1")
    plt.ylim(0.9, 1.0)
    plt.xlabel("epoch")
    plt.ylabel("test accuracy")
    plt.legend()
    plt.title("MNIST: learned vs hand-designed first layer")
    plt.savefig("outputs/figures/ext_gabor_accuracy.png", dpi=150, bbox_inches="tight")


# trains the Gabor-conv1 network with Task 1's exact settings and compares it with the learned baseline
def main(argv):
    torch.manual_seed(42)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    learned = NeuralNetwork()
    learned.load_state_dict(torch.load("models/mnist_cnn.pth", weights_only=True))
    target_norm = learned.conv1.weight.detach().flatten(1).norm(dim=1).mean().item()

    model = gabor_network(target_norm).to(device)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Gabor bank scaled to learned-filter norm {target_norm:.3f}; trainable params {trainable}")

    train_set, test_set = load_datasets(datasets.MNIST)
    logs = train_network(model, train_set, test_set, epochs=5, batch_size=64, device=device)
    frozen_ok = torch.allclose(model.conv1.weight.cpu(), gabor_bank(target_norm))
    print("conv1 unchanged after training:", frozen_ok)

    torch.save(model.state_dict(), "models/mnist_cnn_gabor.pth")
    with open("outputs/ext_gabor_epochs.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["epoch", "examples_seen", "train_loss", "train_acc", "test_loss", "test_acc"])
        writer.writerows(logs["epoch"])

    raw = datasets.MNIST("data", train=True, download=True).data[0].numpy().astype(np.float32) / 255
    plot_bank(model.conv1.weight.detach().cpu(), raw)
    baseline = load_baseline()
    plot_comparison(baseline, logs["epoch"])
    print(f"final test accuracy: learned {baseline[-1][2]:.4f}  Gabor {logs['epoch'][-1][5]:.4f}")
    plt.show()


if __name__ == "__main__":
    main(sys.argv)
