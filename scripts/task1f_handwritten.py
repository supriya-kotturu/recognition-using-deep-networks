# Supriya Kotturu — Project 5, Task 1F: classify my own handwritten digits with the trained CNN
# CS 5330 Computer Vision, Fall 2026 — 2026-11-29

import sys

import cv2
import matplotlib.pyplot as plt
import numpy as np
import torch
from torchvision import datasets

from recognition.data import calculate_mean_std
from task1_eval import load_model

PHOTO = "data/handwritten/digits.jpg"
# digits were written 1..9 then 0, and the photo was taken rotated 90 degrees
LABELS = [1, 2, 3, 4, 5, 6, 7, 8, 9, 0]
ROTATION = cv2.ROTATE_90_CLOCKWISE


# isolates pen ink: pixels much darker than their neighbourhood. A local (adaptive) threshold copes with
# the uneven lighting; the large offset rejects faint pencil ghosts showing through the paper.
# (A blue-colour threshold was tried first, but ink saturation drops to ~60 in places and broke strokes.)
def ink_mask(bgr):
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    mask = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, 51, 40)
    return cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))


# finds one bounding box per digit, merging strokes that overlap horizontally (e.g. the bar of a 4)
def digit_boxes(mask, min_size=80, max_size=500):
    # close small gaps so faint ballpoint strokes form one blob per digit
    joined = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
    contours, _ = cv2.findContours(joined, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    img_h, img_w = mask.shape
    boxes = []
    for c in contours:
        x, y, w, h = cv2.boundingRect(c)
        too_small = max(w, h) < min_size          # pen dots, specks
        too_large = max(w, h) > max_size          # paper edge and shadow boundary
        on_border = x == 0 or y == 0 or x + w >= img_w or y + h >= img_h
        if not (too_small or too_large or on_border):
            boxes.append((x, y, w, h))
    boxes.sort()
    merged = []
    for x, y, w, h in boxes:
        if merged and x <= merged[-1][0] + merged[-1][2]:
            mx, my, mw, mh = merged[-1]
            nx, ny = min(mx, x), min(my, y)
            merged[-1] = (nx, ny, max(mx + mw, x + w) - nx, max(my + mh, y + h) - ny)
        else:
            merged.append((x, y, w, h))
    # re-check size: fragments of the paper edge pass individually but merge into a tall strip
    return [b for b in merged if max(b[2], b[3]) <= max_size]


# crops a digit and formats it like MNIST: thick white strokes on black, fit in 20x20, centred in 28x28
def to_mnist(mask, box):
    x, y, w, h = box
    digit = mask[y:y + h, x:x + w]
    # ballpoint strokes are ~1px after shrinking 100x; thicken so they survive the resize
    stroke = max(3, max(w, h) // 12)
    digit = cv2.dilate(digit, np.ones((stroke, stroke), np.uint8))
    side = max(w, h)
    square = np.zeros((side, side), np.uint8)
    square[(side - h) // 2:(side - h) // 2 + h, (side - w) // 2:(side - w) // 2 + w] = digit
    small = cv2.resize(square, (20, 20), interpolation=cv2.INTER_AREA)
    out = np.zeros((28, 28), np.uint8)
    out[4:24, 4:24] = small
    return out


# runs the 28x28 crops through the network using the same normalization as training
@torch.no_grad()
def classify(model, crops):
    mean, std = calculate_mean_std(datasets.MNIST)
    batch = torch.tensor(np.stack(crops), dtype=torch.float32).unsqueeze(1) / 255
    outputs = model((batch - mean) / std)
    return outputs.argmax(dim=1).tolist()


# shows each 28x28 input with its prediction and true label
def plot_results(crops, preds):
    plt.figure(figsize=(10, 2.6))
    for i, (crop, pred) in enumerate(zip(crops, preds)):
        plt.subplot(1, len(crops), i + 1)
        plt.imshow(crop, cmap="gray")
        colour = "green" if pred == LABELS[i] else "red"
        plt.title(f"pred {pred}\ntrue {LABELS[i]}", color=colour, fontsize=9)
        plt.xticks([])
        plt.yticks([])
    plt.savefig("outputs/figures/task1f_handwritten.png", dpi=150, bbox_inches="tight")
    plt.show()


# segments the photo into digits, classifies them, and reports accuracy
def main(argv):
    photo = cv2.rotate(cv2.imread(argv[1] if len(argv) > 1 else PHOTO), ROTATION)
    mask = ink_mask(photo)
    boxes = digit_boxes(mask)
    if len(boxes) != len(LABELS):
        print(f"found {len(boxes)} digits, expected {len(LABELS)}; boxes: {boxes}")
        return
    crops = [to_mnist(mask, b) for b in boxes]
    preds = classify(load_model(), crops)
    for label, pred in zip(LABELS, preds):
        print(f"true {label}  pred {pred}  {'ok' if label == pred else 'WRONG'}")
    print(f"accuracy: {sum(p == l for p, l in zip(preds, LABELS))}/{len(LABELS)}")
    plot_results(crops, preds)


if __name__ == "__main__":
    main(sys.argv)
