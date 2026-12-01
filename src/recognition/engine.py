# Supriya Kotturu
# CS 5330 Computer Vision, Fall 2026 — 2026-11-21
# Project 5: training and evaluation loops shared by every task

import torch
import torch.nn.functional as F

# trains for one epoch; returns (examples seen, batch loss) pairs for plotting and the updated count
def train_epoch(model, loader, optimizer, device, seen = 0):
    model.train()
    history = []
    for images, labels in loader: 
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()
        loss = F.nll_loss(model(images), labels)
        loss.backward()
        optimizer.step()
        seen+= len(images)
        history.append((seen, loss.item()))
    return history, seen

# returns mean loss and accuracy over a loader, with dropout off and no gradients
@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    total_loss, correct = 0.0, 0
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        output = model(images)
        total_loss += F.nll_loss(output, labels, reduction="sum").item()
        correct += (output.argmax(dim=1) == labels).sum().item()
    n = len(loader.dataset)
    return total_loss / n, correct / n