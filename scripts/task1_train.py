# Supriya Kotturu — Project 5, Task 1A–D: train a CNN on MNIST digits, save plots and weights
# CS 5330 Computer Vision, Fall 2026 — 2026-11-21

import csv
import sys

import matplotlib.pyplot as plt
import torch
from torch.utils.data import DataLoader
from torchvision import datasets

from recognition.data import load_datasets
from recognition.engine import evaluate, train_epoch
from recognition.models import NeuralNetwork


# plots the first six test digits in a 2x3 grid with their labels
def plot_first_six(test_set):
    plt.figure()
    for i in range(6):
        img, label = test_set[i]
        plt.subplot(2, 3, i + 1)
        plt.imshow(img[0], cmap="gray")
        plt.title(f"Label: {label}")
        plt.xticks([])
        plt.yticks([])
        
    plt.savefig("outputs/figures/task1a_first_six.png", dpi=150, bbox_inches="tight")
    plt.show()

# trains for `epochs` epochs, evaluating on train and test before training and after each epoch
def train_network(model, train_set, test_set, epochs, batch_size, device):
    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True)
    train_eval_loader = DataLoader(train_set, batch_size=1000)
    test_loader = DataLoader(test_set, batch_size=1000)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01, momentum=0.5)

    logs = {"batch": [], "epoch": []}
    seen = 0
    for epoch in range(epochs + 1):
        if epoch > 0:
            history, seen = train_epoch(model, train_loader, optimizer, device, seen)
            logs["batch"] += history
        train_loss, train_acc = evaluate(model, train_eval_loader, device)
        test_loss, test_acc = evaluate(model, test_loader, device)
        logs["epoch"].append((epoch, seen, train_loss, train_acc, test_loss, test_acc))
        print(f"epoch {epoch}: train acc {train_acc:.4f}  test acc {test_acc:.4f}")
    return logs


# writes per-epoch train/test loss and accuracy to a CSV for the report
def save_epoch_log(logs, path="outputs/task1c_epochs.csv"):
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["epoch", "examples_seen", "train_loss", "train_acc", "test_loss", "test_acc"])
        writer.writerows(logs["epoch"])


# saves the loss plot (train per batch, test per epoch) and the train/test accuracy plot
def plot_training(logs):
    seen_b, loss_b = zip(*logs["batch"])
    epochs, seen_e, _, train_acc, test_loss, test_acc = zip(*logs["epoch"])

    plt.figure()
    plt.plot(seen_b, loss_b, color="blue", linewidth=0.5, label="Train loss")
    plt.scatter(seen_e, test_loss, color="red", zorder=3, label="Test loss")
    plt.xlabel("number of training examples seen")
    plt.ylabel("negative log likelihood loss")
    plt.legend()
    plt.savefig("outputs/figures/task1c_loss.png", dpi=150, bbox_inches="tight")

    plt.figure()
    plt.plot(epochs, train_acc, "o-", color="blue", label="Train accuracy")
    plt.plot(epochs, test_acc, "o-", color="orange", label="Test accuracy")
    plt.xlabel("epoch")
    plt.ylabel("accuracy")
    plt.legend()
    plt.savefig("outputs/figures/task1c_accuracy.png", dpi=150, bbox_inches="tight")
    plt.show()


# loads MNIST, trains the CNN, saves plots and the trained weights
def main(argv):
    torch.manual_seed(42)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    train_set, test_set = load_datasets(datasets.MNIST)
    plot_first_six(test_set)

    model = NeuralNetwork().to(device)
    logs = train_network(model, train_set, test_set, epochs=5, batch_size=64, device=device)
    # save before plotting: plt.show() blocks, and a killed run must not lose the weights
    torch.save(model.state_dict(), "models/mnist_cnn.pth")
    save_epoch_log(logs)
    plot_training(logs)


if __name__ == "__main__":
    main(sys.argv)