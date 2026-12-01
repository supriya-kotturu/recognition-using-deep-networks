# Supriya Kotturu
# CS 5330 Computer Vision, Fall 2026 — 2026-11-29
# Project 5: sanity tests for the network definitions

import torch
from recognition.models import NeuralNetwork

# the CNN must map a batch of 28x28 greyscale images to 10 class scores
def test_output_shape():
    assert NeuralNetwork()(torch.zeros(2, 1, 28, 28)).shape == (2, 10)