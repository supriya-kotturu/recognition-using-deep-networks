# Supriya Kotturu
# CS 5330 Computer Vision, Fall 2026 — 2026-11-21
# Project 5: the Task 1 CNN and the configurable CNN used by the Task 4 sweep

import torch
import torch.nn as nn 
import torch.nn.functional as F 


# the Task 1 CNN: two conv + pool blocks, then two fully connected layers
class NeuralNetwork(nn.Module):

    # image           conv1 (10 filters, each 1×5×5)     conv2 (20 filters, each 10×5×5)
    # [1,28,28]  ──►  [10,24,24] ─pool─► [10,12,12]  ──►  [20,8,8] ─pool─► [20,4,4]
    #                  10 simple features                  20 combos of those 10 features
    def __init__(self):
        super().__init__()
        # 1 channel (grayscale image) (28x28) px
        # 10 filters of size [5x5]
        # OUTPUT = 10 (24x24) px
        self.conv1 = nn.Conv2d(1,10, kernel_size=5)

        # 10 channels
        # 20 filters
        # OUTPUT = 20 (8x8) px
        self.conv2 = nn.Conv2d(10, 20, kernel_size=5)

        # probability of getting each value zeroed out during training = 0.5
        self.dropout = nn.Dropout(0.5)

        # the output of previous max-pool layer becomes the input layer
        # max-pool - divides 8x8 by 2 => 4 x 4
        # 28 ─conv1(5×5)─► 24 ─pool─► 12 ─conv2(5×5)─► 8 ─pool─► 4
        # 20 * 4 x 4 channels
        # 50 hidden nodes
        self.fc1 = nn.Linear(20 * 4 * 4, 50)
        self.fc2 = nn.Linear(50, 10)


    # computes a forward pass: image batch -> 10 log-probabilities per image
    def forward(self, x):
        # Max-pool over the first Conv layer with kernel size = 2 = stride
        x = F.relu(F.max_pool2d(self.conv1(x), 2))  # [N,10,12,12]
        
        # conv2(x) → dropout → max_pool2d(kernel=2, stride=2) → relu
        # Add drop-out layer after Conv layeer with kernel size = 2 = stride
        x = self.dropout(self.conv2(x))             # [N,20,8,8]
        
        # Add max-pool on the drop-out layer
        x = F.relu(F.max_pool2d(x, 2))              # [N,20,4,4]
        
        x = x.flatten(1)
        x = F.relu(self.fc1(x))
        return F.log_softmax(self.fc2(x), dim=1)


ACTIVATIONS = {
    "relu": F.relu,
    "sigmoid": torch.sigmoid,
    "tanh": torch.tanh,
    "gelu": F.gelu,
    "leaky_relu": F.leaky_relu,
}


# Task 4: same layout as NeuralNetwork, with the swept settings exposed as arguments.
# `activation` is used after both conv blocks and fc1; `output_head` optionally squashes the
# final logits ("relu" or "sigmoid") before log_softmax, to test what the output layer tolerates.
class ConfigurableCNN(nn.Module):
    # builds the layers; fc1's input size is measured with a dummy pass so filter counts can change
    def __init__(self, conv1_filters=10, conv2_filters=20, dropout=0.5, fc_nodes=50,
                 activation="relu", output_head="none"):
        super().__init__()
        self.act = ACTIVATIONS[activation]
        self.head = {"none": None, "relu": F.relu, "sigmoid": torch.sigmoid}[output_head]
        self.conv1 = nn.Conv2d(1, conv1_filters, kernel_size=5)
        self.conv2 = nn.Conv2d(conv1_filters, conv2_filters, kernel_size=5)
        self.dropout = nn.Dropout(dropout)
        with torch.no_grad():
            flat = self._features(torch.zeros(1, 1, 28, 28)).shape[1]
        self.fc1 = nn.Linear(flat, fc_nodes)
        self.fc2 = nn.Linear(fc_nodes, 10)

    # conv1 -> pool -> act -> conv2 -> dropout -> pool -> act -> flatten
    def _features(self, x):
        x = self.act(F.max_pool2d(self.conv1(x), 2))
        x = self.act(F.max_pool2d(self.dropout(self.conv2(x)), 2))
        return x.flatten(1)

    # forward pass: batch [N,1,28,28] -> log-probabilities [N,10]
    def forward(self, x):
        x = self.act(self.fc1(self._features(x)))
        x = self.fc2(x)
        if self.head is not None:
            x = self.head(x)
        return F.log_softmax(x, dim=1)
