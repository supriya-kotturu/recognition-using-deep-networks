# Supriya Kotturu — Project 5, Task 1E: load the trained CNN and run it on the first 10 test digits
# CS 5330 Computer Vision, Fall 2026 — 2026-11-29

import sys

import matplotlib.pyplot as plt
import torch
from torchvision import datasets

from recognition.data import load_datasets
from recognition.models import NeuralNetwork


# builds a fresh network, loads the trained weights, and switches to eval mode
def load_model(path="models/mnist_cnn.pth"):
    model = NeuralNetwork()
    model.load_state_dict(torch.load(path, weights_only=True))
    model.eval()
    return model


# prints the 10 outputs, predicted digit, and true label for each of the first n test images
@torch.no_grad()
def predict_first(model, test_set, n=10):
    images = torch.stack([test_set[i][0] for i in range(n)])
    labels = [test_set[i][1] for i in range(n)]
    outputs = model(images)
    preds = outputs.argmax(dim=1)
    for i in range(n):
        values = " ".join(f"{v:6.2f}" for v in outputs[i].tolist())
        print(f"{i}: [{values}]  pred={preds[i].item()}  label={labels[i]}")
    return images, preds


# plots the first nine images in a 3x3 grid with the prediction above each
def plot_predictions(images, preds):
    plt.figure()
    for i in range(9):
        plt.subplot(3, 3, i + 1)
        plt.imshow(images[i][0], cmap="gray")
        plt.title(f"Prediction: {preds[i].item()}")
        plt.xticks([])
        plt.yticks([])
    plt.tight_layout()
    plt.savefig("outputs/figures/task1e_predictions.png", dpi=150, bbox_inches="tight")
    plt.show()


# loads the model and test set, prints predictions, and plots the 3x3 grid
def main(argv):
    model = load_model()
    _, test_set = load_datasets(datasets.MNIST)
    images, preds = predict_first(model, test_set)
    plot_predictions(images, preds)


if __name__ == "__main__":
    main(sys.argv)
