# Supriya Kotturu — Project 5, Task 2: examine the trained CNN's first layer and its effect on an image
# CS 5330 Computer Vision, Fall 2026 — 2026-11-29

import sys

import cv2
import matplotlib.pyplot as plt
import numpy as np
import torch
from torchvision import datasets

from task1_eval import load_model


# prints conv1's weight tensor shape and each 5x5 filter
def print_filters(weights):
    print("conv1 weight shape:", tuple(weights.shape))
    np.set_printoptions(precision=3, suppress=True)
    for i in range(weights.shape[0]):
        print(f"\nfilter {i}:\n{weights[i, 0].numpy()}")


# plots the ten 5x5 filters in a 3x4 grid
def plot_filters(weights):
    plt.figure(figsize=(6, 5))
    for i in range(weights.shape[0]):
        plt.subplot(3, 4, i + 1)
        plt.imshow(weights[i, 0], cmap="viridis")
        plt.title(f"Filter {i}")
        plt.xticks([])
        plt.yticks([])
    plt.tight_layout()
    plt.savefig("outputs/figures/task2a_filters.png", dpi=150, bbox_inches="tight")


# applies each filter to the image with filter2D; plots filter and result side by side (5 rows x 4 cols)
def plot_filter_effects(weights, image):
    plt.figure(figsize=(6, 8))
    for i in range(weights.shape[0]):
        kernel = weights[i, 0].numpy()
        # filter2D computes correlation, which is exactly what Conv2d computes (no kernel flip)
        filtered = cv2.filter2D(image, -1, kernel)
        plt.subplot(5, 4, 2 * i + 1)
        plt.imshow(kernel, cmap="gray")
        plt.xticks([])
        plt.yticks([])
        plt.subplot(5, 4, 2 * i + 2)
        plt.imshow(filtered, cmap="gray")
        plt.xticks([])
        plt.yticks([])
    plt.tight_layout()
    plt.savefig("outputs/figures/task2b_filter_effects.png", dpi=150, bbox_inches="tight")


# loads the trained model, prints its structure, and visualizes conv1's filters and their effect
def main(argv):
    model = load_model()
    print(model)

    with torch.no_grad():
        weights = model.conv1.weight.cpu()
        print_filters(weights)
        plot_filters(weights)

        train_set = datasets.MNIST("data", train=True, download=True)
        image = train_set.data[0].numpy().astype(np.float32) / 255
        print(f"\nfirst training example label: {train_set.targets[0].item()}")
        plot_filter_effects(weights, image)

    plt.show()


if __name__ == "__main__":
    main(sys.argv)
