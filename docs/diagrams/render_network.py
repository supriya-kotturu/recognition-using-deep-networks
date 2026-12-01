# Supriya Kotturu — Project 5: draws the Task 1B network diagram (PNG twin of task1b_network.mmd)
# CS 5330 Computer Vision, Fall 2026 — 2026-11-30
# mermaid-cli was not available offline, so the PNG is drawn with matplotlib using the same
# layout, labels and pastel colour per layer type as the Mermaid source.

import sys

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

COLOURS = {  # fill, edge — one pastel per component type
    "io": ("#e8e8e8", "#888888"),
    "conv": ("#cfe2ff", "#5b8def"),
    "pool": ("#d4f4dd", "#4caf6a"),
    "drop": ("#fff3c4", "#d4a017"),
    "fc": ("#e6d9ff", "#8a63d2"),
}
# (label, type) in forward order; first row = feature extractor, second row = classifier
ROW1 = [("Input image\n1 × 28 × 28", "io"), ("conv1\n10 filters 5×5\n→ 10×24×24", "conv"),
        ("max pool 2×2\n+ ReLU\n→ 10×12×12", "pool"), ("conv2\n20 filters 5×5\n→ 20×8×8", "conv"),
        ("dropout\np = 0.5", "drop"), ("max pool 2×2\n+ ReLU\n→ 20×4×4", "pool")]
ROW2 = [("flatten\n→ 320", "pool"), ("fc1 Linear\n320 → 50\n+ ReLU", "fc"),
        ("fc2 Linear\n50 → 10", "fc"), ("log_softmax\n→ 10 log-probs", "io")]
BOX_W, BOX_H, GAP = 1.9, 1.1, 1.0


# draws one rounded box with its label and returns its (left, right, centre-y)
def draw_box(ax, x, y, label, kind):
    fill, edge = COLOURS[kind]
    ax.add_patch(FancyBboxPatch((x, y), BOX_W, BOX_H, boxstyle="round,pad=0.05,rounding_size=0.12",
                                fc=fill, ec=edge, lw=1.5))
    ax.text(x + BOX_W / 2, y + BOX_H / 2, label, ha="center", va="center", fontsize=9)
    return x, x + BOX_W, y + BOX_H / 2


# draws a labelled arrow between two points
def arrow(ax, start, end, label=""):
    ax.annotate("", xy=end, xytext=start, arrowprops=dict(arrowstyle="->", lw=1.3, color="#444"))
    if label:
        ax.text((start[0] + end[0]) / 2, (start[1] + end[1]) / 2 + 0.12, label,
                ha="center", va="bottom", fontsize=7, color="#444")


# draws a row of boxes inside a titled group box; returns the box geometry
def draw_row(ax, items, x0, y, title, group_kind, arrow_labels):
    boxes = [draw_box(ax, x0 + i * (BOX_W + GAP), y, label, kind) for i, (label, kind) in enumerate(items)]
    for (a, b, lab) in zip(boxes, boxes[1:], arrow_labels):
        arrow(ax, (a[1] + 0.05, a[2]), (b[0] - 0.05, b[2]), lab)
    fill, edge = COLOURS[group_kind]
    right = boxes[-1][1]
    ax.add_patch(FancyBboxPatch((x0 - 0.3, y - 0.35), right - x0 + 0.6, BOX_H + 0.95,
                                boxstyle="round,pad=0.02", fc="none", ec=edge, lw=1.2, ls="--"))
    ax.text(x0 - 0.2, y + BOX_H + 0.38, title, fontsize=10, fontweight="bold", color=edge)
    return boxes


# renders the full diagram to docs/diagrams/task1b_network.png
def main(argv):
    fig, ax = plt.subplots(figsize=(15, 5.2))
    top = draw_row(ax, ROW1, 0.0, 2.6, "Feature extractor", "conv",
                   ["normalised", "feature maps", "downsampled", "feature maps", "regularised"])
    bottom = draw_row(ax, ROW2, 0.0, -0.2, "Classifier", "fc", ["vector", "hidden", "scores"])
    # elbow connector: down from the last pool box, left along the gap between rows, down into flatten
    last, first = top[-1], bottom[0]
    x_from, x_to = (last[0] + last[1]) / 2, (first[0] + first[1]) / 2
    y_mid = 2.6 - 0.35 - 0.25
    ax.plot([x_from, x_from, x_to], [2.6 - 0.05, y_mid, y_mid], color="#444", lw=1.3)
    arrow(ax, (x_to, y_mid), (x_to, -0.2 + BOX_H + 0.05))
    ax.text((x_from + x_to) / 2, y_mid + 0.06, "20 × 4 × 4", ha="center", va="bottom", fontsize=7, color="#444")
    ax.set_xlim(-0.6, 6 * BOX_W + 5 * GAP + 0.6)
    ax.set_ylim(-0.8, 4.6)
    ax.axis("off")
    fig.savefig("docs/diagrams/task1b_network.png", dpi=200, bbox_inches="tight", facecolor="white")


if __name__ == "__main__":
    main(sys.argv)
