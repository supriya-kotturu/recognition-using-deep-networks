# Supriya Kotturu
# CS 5330 Computer Vision, Fall 2026 — 2026-11-21
# Project 5: dataset loading and normalization shared by every task

import torch
from torchvision import transforms

# computes the training set's pixel mean and std, so test data never influences normalization
def calculate_mean_std(dataset_cls):
    raw = dataset_cls("data", train=True, download=True)
    pixels = raw.data.float()/255
    return pixels.mean().item(), pixels.std().item()

# returns the train and test sets, both normalized with the training statistics
def load_datasets(dataset_cls):
    mean, std = calculate_mean_std(dataset_cls)
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((mean,), (std,))
    ])
    train_set = dataset_cls("data", train=True, download=True, transform=transform)
    test_set = dataset_cls("data", train=False, download=True, transform=transform)

    return train_set, test_set

# loads a whole split as one normalized tensor on `device` — the sweep trains ~50 models, and
# per-image PIL transforms in a DataLoader dominate run time for 28x28 data
def load_tensors(dataset_cls, train, device):
    mean, std = calculate_mean_std(dataset_cls)
    raw = dataset_cls("data", train=train, download=True)
    images = ((raw.data.float() / 255 - mean) / std).unsqueeze(1)
    return images.to(device), raw.targets.to(device)


# minimal DataLoader stand-in over in-memory tensors; works with engine.train_epoch / evaluate
class TensorBatches:
    # stores the tensors, batch size, and whether to reshuffle each pass
    def __init__(self, images, labels, batch_size, shuffle):
        self.images, self.labels = images, labels
        self.batch_size, self.shuffle = batch_size, shuffle
        self.dataset = labels  # evaluate() reads len(loader.dataset)

    # yields (images, labels) batches, in a new random order each epoch when shuffling
    def __iter__(self):
        n = len(self.labels)
        order = torch.randperm(n, device=self.labels.device) if self.shuffle else torch.arange(n, device=self.labels.device)
        for start in range(0, n, self.batch_size):
            idx = order[start:start + self.batch_size]
            yield self.images[idx], self.labels[idx]
