# Project 5: Recognition using Deep Networks

> Source: `task.pdf` (Canvas, course 260899, assignment 3473344). Converted to Markdown for agent access.

- **Due:** Dec 2 by 2:59am
- **Points:** 30

## Overview

This project is about learning how to build, train, analyze, and modify a deep network for a recognition task. We will be using the MNIST digit recognition data set, primarily because it is simple enough to build and train a network without a GPU, but also because it is challenging enough to provide a good example of what deep networks can do. The final task will explore using object detection and recognition on an underwater data set using a YOLO network. For the final task I recommend using Claude Code or a similar assistant, though I am also providing code you can use directly for these tasks without having to write your own.

As this is the last defined project, the last task of this project is to propose and design your final project. I would suggest thinking about this earlier than later and discussing it with me in office hours.

---

## Tasks

### 1. Build and train a network to recognize digits

The first task is to build and train a network to do digit recognition using the MNIST data base, then save the network to a file so it can be re-used for the later tasks. Strong recommendation: use PyTorch (`torch`) and `torchvision` (install via pip).

- PyTorch Home Page: https://pytorch.org
- PyTorch Tutorial (Fashion MNIST — use MNIST digits instead): https://pytorch.org/tutorials/beginner/basics/intro.html
- Alternate MNIST digits tutorial: https://nextjournal.com/gkoehler/pytorch-mnist

Write well-structured Python. **All** code must be in functions except the top-level call, which is conditioned on whether the file is executed or imported. Use the structure below (**graded**). **No Jupyter notebooks.**

```python
# Your name here and a short header

# import statements
import sys

# class definitions
class MyNetwork(nn.Module):
    def __init__(self):
        pass

    # computes a forward pass for the network
    # methods need a summary comment
    def forward(self, x):
        return x

# useful functions with a comment for each function
def train_network( arguments ):
    return

# main function (yes, it needs a comment too)
def main(argv):
    # handle any command line arguments in argv

    # main function code
    return

if __name__ == "__main__":
    main(sys.argv)
```

#### A. Get the MNIST digit data set

MNIST: training set of 60k 28x28 labeled digits, test set of 10k 28x28 labeled digits. Import via `torchvision.datasets.MNIST`. Use matplotlib pyplot or OpenCV to look at the **first six example digits of the test set** (don't shuffle the test set, so you always get the same six). Use pyplot `subplot` to make a grid.

*Report: include a plot of the first six example digits from the test set.*

#### B. Build a CNN network model

Create a network with these layers:

1. Convolution layer with 10 5x5 filters
2. Max pooling layer with a 2x2 window and a ReLU applied
3. Convolution layer with 20 5x5 filters
4. Dropout layer with 0.5 dropout rate (50%)
5. Max pooling layer with a 2x2 window and a ReLU applied
6. Flatten, then fully connected Linear layer with 50 nodes + ReLU on output
7. Final fully connected Linear layer with 10 nodes + `log_softmax` on output

Design lives in the constructor and `forward` method of your Network class (derived from `torch.nn.Module`).

*Report: diagram of your network (photo of hand-drawn is fine).*

#### C. Train the model

Train for **at least five epochs**, one epoch at a time, evaluating on **both training and test sets after each epoch**. Batch size of your choice. Plot training and testing error (example plot: train loss as blue line vs. number of training examples seen; test loss as red dots; y-axis = negative log likelihood loss).

*Report: collect accuracy scores and plot training and testing accuracy (different colors).*

#### D. Save the network to a file

When trained, save it to a file.

#### E. Read the network and run it on the test set

**In a separate Python file**, read the network and run the model on the **first 10 examples** of the test set. Set the network to evaluation mode first (`network.eval()`) — in training mode dropout randomly zeros node values; in eval mode it scales so the same input gives the same output every time.

For each example, print on the command line:
- the 10 network output values (2 decimal places),
- the index of the max output value,
- the correct label.

Network should classify all 10 correctly (maybe one mistake). Also plot the **first 9 digits as a 3x3 grid** with the prediction above each.

*Report: table (or screenshot) of printed values, and the 3x3 plot.*

#### F. Test the network on new inputs

Write digits 0–9 in your own handwriting on white paper (not too close together), with **thick** lines (marker/sharpie; whiteboard may work). Photograph, crop each digit to its own square image; optionally scale to 28x28 and check they're visible. ImageMagick is useful for crop/resize on the command line.

In a separate file (or as the last step of the previous task): read the images, convert to greyscale, resize to 28x28 if needed, run through the network. Double-check digits remain visible after resizing. **Match intensities to the test data** — MNIST digits are white-on-black or black-on-white? **You may need to invert your photos.**

*Report: show the digits and their classified result.*

---

### 2. Examine your network

Separate code file from task 1. Read in the trained network first and **print the model** (shows structure and layer names).

#### A. Analyze the first layer

Get first-layer weights by layer name from the printout (should be `conv1`): `model.conv1.weight`. Shape should be `[10, 1, 5, 5]` (10 filters, 1 input channel, 5x5). Access the ith filter with `weights[i, 0]`. **Print the filter weights and their shape.**

Visualize the ten filters with pyplot (`figure`, `subplot`, `imshow`) in a **3x4 grid**. Set `xticks` and `yticks` to `[]` for a cleaner plot.

#### B. Show the effect of the filters

Use OpenCV `filter2D` to apply the 10 filters to the **first training example image**. Plot the 10 filtered images (example layout: 5 rows x 4 columns alternating filter / filtered image). Tell PyTorch not to compute gradients:

```python
with torch.no_grad():
    # put your code here
```

*Report: include the plot and note whether the results make sense given the filters.*

---

### 3. Re-implement the network using transformer layers

Replace conv layers with transformer layers. Four things:

1. **Tokenize:** divide the image into patches (patches may overlap). Each patch goes through a single linear layer to become a token.
2. **Create the transformer encoder:** define Transformer layer parameters and decide how many layers.
3. **Single token from encoder output:** either average all tokens, or add a special CLS token and use it to classify.
4. **Classification head:** generally one linear layer (+ ReLU, optional dropout) followed by the output layer with as many nodes as classes.

Template for a `NetTransformer` class (everything except `forward` is completed):
https://northeastern.instructure.com/courses/260899/files/43678109?wrap=1

Inputs/outputs match the CNN, so it should be a clean substitution.

*Report: results of running the transformer model with default settings.*

---

### 4. Design your own experiment

Experiment with one of your deep networks on MNIST or **Fashion MNIST** (recommended — harder, more room to see effects). Pick **at least three dimensions** to vary and try to optimize performance and/or training time. **Automate** the process.

Potential dimensions:
- Number of convolution or transformer layers
- Convolution stride or transformer patch stride
- Size of convolution filters or transformer patches
- Number of conv filters in a layer, or number of transformer heads
- Hidden nodes in the Dense layer, or transformer dimension and MLP size
- Dropout rates
- Adding/removing dropout layers
- Pooling filter size (CNN only)
- Number/location of pooling layers (CNN only)
- Activation function per layer
- Number of training epochs
- Batch size

#### A. Develop a plan

Choose what to explore and metrics. Determine ranges (L options in dim 1, M in dim 2, N in dim 3). No need for full L*M*N grid — consider linear search: hold two constant, optimize the third, round-robin or randomized. Plan to evaluate **50–100 network variations** (automate; simplify if too slow).

#### B. Predict the results

Before evaluating, write a **hypothesis** for each dimension. *Report: include hypotheses and whether results supported them.*

#### C. Execute your plan

Run the evaluation and report the results.

---

### 5. Train a YOLO network on the Marine Situ data

Underwater image dataset from Seattle company Marine Situ, in Canvas `Files::Data::MarineSitu`. Start by downloading the **seattle-aquarium** set. Task: detect and recognize categories such as fish, seal, diver. LLM assistance suggested; example code provided. Goal: show the challenges of real data and the design decisions in building a dataset and training a model.

#### A. Build training, validation, and test sets

Use `coco2yolo-v2.py` + `category_statistics.py` (download: https://northeastern.instructure.com/courses/260899/files/45241150?wrap=1) or write your own. Convert COCO annotations in `output.json` into YOLO format/organization. Decide how to build train/val/test given categories, annotation counts, and capture method. Avoid similarity across sets; images are in time order.

You may use just `seattle-aquarium-pier`, or combine with the **stereo** dataset (overlapping categories). The script removes crowd and fish school categories from stereo and aligns object IDs.

Issues to consider:

- **Images are a time sequence.** Captured in short recording sessions; consecutive frames nearly identical. Random per-image assignment leaks near-duplicates into test → inflated results. The date/time stamp between the **second and third `=`** in each filename is the session start time — keep sessions together.
- **Categories are imbalanced.** fish > 3000 annotations; cage < 50. Some categories appear in few sessions (all `rov` annotations come from one six-hour period), so not every category can be in every set. Decide priority: training has every category, val/test cover many categories, or each set hits a target size.
- **Images ≠ annotations.** Annotations per image vary a lot by session; a 200-image val set might have 250 or 1000 annotations. Some images have none — still useful as background.
- **Small val/test sets are noisy.** 1–2 examples of a category → essentially random score. Ultralytics uses val to pick best weights, so a poor val set affects the model, not just evaluation. May be better to have 0 val examples for small classes and focus on common ones.
- **Combining datasets.** Category names/IDs must match (stereo `Crab` → `crustacea`). Stereo wasn't annotated for diver/rov, so those appear as background. Stereo images come in near-identical left/right pairs — keep both in the same set.

`coco2yolo-v2.py` needs `category_statistics.py` in the same directory. It divides images into **time units** (atomic; default unit = one day). `--divisions N` splits each day into N hour blocks (N divides 24; 4 → six-hour blocks). A recording session is never split across units. `--method` picks units for val/test:

- `random`: shuffle units, fill test then val until each has at least `--min-test` / `--min-val` images (default 200). `--seed` for repeatability.
- `chronological`: latest units → test; units just before → val.
- `coverage`: val and test take turns greedily picking the unit adding the most missing categories. A unit stays in train if it's the last training source of a category, or removing it would leave less than `--min-train-fraction` (default 0.3) of a category's annotations in train.

Example (seattle-aquarium-pier, six-hour units, coverage):

```bash
python3 coco2yolo-v2.py seattle-aquarium-pier/output.json --method coverage --divisions 4 --seed 1
```

The script prints images/annotations per category, units assigned to val/test, and categories missing from val/test. Writes images, YOLO label files, and `data.yaml` into `yolo_dataset/` next to the json. Settings recorded at top of `data.yaml`. `--overwrite` replaces existing `yolo_dataset`; `--csv` saves per-category counts. Per-category train/val/test table for the report:

```bash
python3 category_statistics.py seattle-aquarium-pier/yolo_dataset/data.yaml --csv split_counts.csv
```

Try several seeds and methods before deciding. Custom method: write a function with the same args as `split_random()` and add to the `SPLIT_METHODS` dict.

Combining: build seattle-aquarium-pier first, then stereo using the seattle class list:

```bash
python3 coco2yolo-v2.py mcrl-stereo-optiocal/output-stereo.json --method coverage --divisions 4 \
    --drop "Fish School" --rename Crab=crustacea --lowercase \
    --classes-from seattle-aquarium-pier/yolo_dataset/data.yaml
```

Then write a combined yaml listing both directories per set (copy `nc` and `names` from seattle `data.yaml`):

```yaml
path: /full/path/to/marineSitu
train: [seattle-aquarium-pier/yolo_dataset/images/train, mcrl-stereo-optiocal/yolo_dataset/images/train]
val: [seattle-aquarium-pier/yolo_dataset/images/val, mcrl-stereo-optiocal/yolo_dataset/images/val]
test: [seattle-aquarium-pier/yolo_dataset/images/test, mcrl-stereo-optiocal/yolo_dataset/images/test]
```

#### B. Train an Ultralytics YOLO model (e.g. v11)

Use provided `train_yolo.py` or your own. Fine-tune a pre-trained YOLO model on your dataset. Compute: Google Colab T4 (free), Northeastern Explorer cluster, or own GPU.

Issues to consider:

- **Model size.** n, s, m, l, x — larger = more accurate, slower, more memory. Start with **n**.
- **Image size.** Images are 1920x1080. YOLO scales long side to imgsz; at 640 a small fish may be a few pixels. Larger helps small objects but is slower/more memory.
- **Batch size.** OOM → reduce. Larger imgsz generally needs smaller batch.
- **Overfitting.** Compare train vs val/test. If train keeps rising and val/test don't, more epochs won't help. Reference run, default settings, 10 epochs: train mAP50 0.75, test mAP50 0.24 (pay attention to how it's computed).
- **Choosing weights.** `last.pt` (last epoch) vs `best.pt` (best val score). With small val, best may be best partly by chance.
- **Augmentation.** Mosaic (4 images in one) adds variety/scales but unrealistic frames. Ultralytics disables mosaic for the last `close_mosaic` epochs (default 10) — so with only 10 epochs, mosaic is never used.
- **Reading scores.** mAP50: correct if IoU ≥ 50%. mAP50-95: averaged over IoU 50–95%, rewards precise boxes. Overall mAP is the mean over categories — a category with 1 test example counts as much as fish with thousands. Look at per-category scores alongside example counts.

`train_yolo.py` arguments:

- `--model`: pre-trained model (default `yolo26n.pt`; `yolo11n.pt` for v11)
- `--imgsz`: image size (default 960)
- `--epochs`: epochs (default 10)
- `--batch`: batch size (default 8)
- `--close-mosaic`: disable mosaic for last N epochs (default 10)
- `--continue`: continue from last saved weights of the run
- `--eval-weights`: evaluate `best` or `last` after training (default best)

Example (20 epochs, mosaic for first 10):

```bash
python3 train_yolo.py seattle-aquarium-pier/yolo_dataset/data.yaml --epochs 20 --close-mosaic 10
```

Each run creates a stage dir `runs/<name>/stageNN` (e.g. `runs/seattle-aquarium-pier_yolo26n/stage01`) with standard Ultralytics output (weights, `results.csv`, plots). The script prints a per-category table (count, mAP50, mAP50-95) for train/val/test, writes `scores.csv` in the stage dir; `history.csv` in the run dir has one line per stage.

`--continue` trains E more epochs (default 10) from previous stage's `last.pt`. LR schedule restarts each stage, so 2×10 ≠ 1×20. Use `--name` for a separate run with different settings.

```bash
python3 train_yolo.py seattle-aquarium-pier/yolo_dataset/data.yaml --continue
```

Device order: CUDA → Apple Silicon → CPU. Apple M1 Ultra: ~30 min for 10 epochs at defaults. On Colab: pip install ultralytics, save `runs/` to Google Drive. `path` in `data.yaml` is absolute — edit it if building and training on different machines.

**Report:** how you created the datasets; table of split and annotations per category in train/val/test; YOLO training design decisions; table of per-category results on train and test (your choice of metric, explain why).

---

## Final Project Design

Think about the final project. Groups up to four. Slightly larger than a defined project (scaled up for >2 people). Ideas:

- Significant continuation of a defined project
- ML on a new dataset
- Application of your choice (e.g. tracking billiard balls and showing paths)
- Computer vision competitions (e.g. Kaggle)
- More MarineSitu work — a third dataset with many fish types

*Submit a one-page proposal PDF to the **Final Project Proposal** portal on Gradescope (separate from Project 5). Include all group member names and tag them.*

---

## Extensions

- Evaluate more dimensions on task 3 [sic — likely task 4].
- Evaluate different YOLO design decisions (dataset or model).
- Explore a different CV task with available data.
- Load a pre-trained PyTorch network and analyze its first couple of conv layers as in task 2.
- Replace MNIST network's first layer with a fixed filter bank (e.g. Gabor), retrain the rest holding layer 1 constant. How does it do?
- More sophisticated patch embedding or classification layers for the Transformer.
- Live video digit recognition app using the trained network.

---

## Report

Short report demonstrating each task; submit **as a PDF** with code. **No code in the report.** Structure:

1. Short description of the overall project in your own words (≤ 200 words).
2. Required images, each with a short description of its meaning.
3. Description and example images of any extensions.
4. Short reflection on what you learned.
5. Acknowledgement of materials/people consulted.

## Submission

Submit to Gradescope: `.py` files, PDF report, and `readme.txt` / `readme.md` containing:

- Your name and group members, if any
- Links/URLs to any videos
- Whether you're using time travel days and how many

Resubmit as often as you like before the deadline.

**Grading/late policy:** by deadline → max 30/30 (base + extensions). Up to a week late → max 26/30 (no extension credit). Eight time travel days per semester, max three per assignment, no fractional days — note usage in readme. For "stuff happens" clause, contact instructor ASAP.

## Required report artifacts checklist

| Task | Artifact |
|---|---|
| 1A | Plot of first 6 test digits |
| 1B | Network diagram |
| 1C | Train/test accuracy (and loss) plot |
| 1E | Table/screenshot of 10 outputs + 3x3 prediction grid |
| 1F | Handwritten digits with classifications |
| 2A | Printed model, filter weights + shape, 3x4 filter grid |
| 2B | Filtered images plot + whether it makes sense |
| 3 | Transformer results with default settings |
| 4 | Plan, hypotheses, results, hypothesis discussion |
| 5 | Dataset split method, per-category split table, training decisions, per-category train/test results table |
