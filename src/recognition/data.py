import torch
from torchvision import transforms

def calculate_mean_std(dataset_cls):
    raw = dataset_cls("data", train=True, download=True)
    pixels = raw.data.float()/255
    return pixels.mean().item(), pixels.std().item()

def load_datasets(dataset_cls):
    mean, std = calculate_mean_std(dataset_cls)
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((mean,), (std,))
    ])
    train_set = dataset_cls("data", train=True, download=True, transform=transform)
    test_set = dataset_cls("data", train=False, download=True, transform=transform)

    return train_set, test_set
