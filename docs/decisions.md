# Decision Log

## D-01: Project layout

**Options**
1. **Flat:** one `.py` per task at the repo root; Task 1E imports `MyNetwork` from `train_mnist.py`.
2. **src package + task scripts:** shared code (models, data, train/eval loops) lives in `src/recognition/`; each task gets a thin script in `scripts/`.

**Trade-offs**
- Flat: what the assignment template literally shows, and Gradescope gets plain files. Downside: Task 1E, Task 2, Task 3 and Task 4 all import from one task's file, so shared code ends up in the wrong place and gets copy-pasted.
- src + scripts: one definition of each model and loop, testable with pytest, the standard layout for Python projects. Downside: needs `uv sync` (editable install) for the imports to work; the Gradescope upload has to keep the folder structure.

**Choice:** 2 (src package + task scripts). Each script still follows the graded structure (header, functions, `main(argv)`, `__main__` guard).

## D-02: Segmenting the handwritten-digit photo (Task 1F)

**Options**
1. **Crop each digit by hand** (ImageMagick or an image editor), as the assignment suggests.
2. **Blue-colour threshold (HSV)**, then contours.
3. **Adaptive grayscale threshold**, then contours, merging boxes that overlap horizontally.

**Trade-offs**
- Hand cropping: no code, but slow and has to be redone for every new photo.
- HSV blue threshold: in theory it ignores pencil ghosts and shadow, but in practice the ink's saturation dropped to ~60 where the light was bright, which broke the 9 and the 0 into fragments (8/10 correct).
- Adaptive threshold: compares each pixel with its own neighbourhood, so it copes with the uneven lighting. A large offset (C=40) rejects faint pencil. The paper edge and shadow have to be removed with size and border filters.

**Choice:** 3. All 10 digits segment cleanly; 9/10 classified correctly (the crossed 7 is read as 9).

## D-03: Data split for the Task 4 sweep

**Options**
1. **50k / 10k / 10k** (train / val / test): carve validation out of the official training set and keep the official test set.
2. **60k / – / 10k:** no validation set; pick winners on test accuracy.
3. **30k / 10k / 30k:** pool all 70k images and re-split, so the test set is as large as the training set.

**Trade-offs**
- 50/10/10: the most training data while keeping selection honest. Test accuracy is measured on 10k images (about ±0.3% standard error).
- No validation: matches Task 1, but choosing winners on the test set biases the final test number upward.
- 30/10/30: test estimates are less noisy (about ±0.2%), but every model gets 40% less training data, so all accuracies should drop.

**Choice:** run the full sweep on both 50/10/10 and 30/10/30 and compare. Supriya chose 30/10/30 to test whether a larger test set changes the conclusions. Hypothesis to check: absolute accuracy drops with 30k training images, but the ranking of settings stays mostly the same.

## D-04: Train / val / test split for the Marine Situ YOLO dataset (Task 5A)

**Options:** compared with `scripts/task5_yolo/compare_splits.py`, which reuses coco2yolo-v2's split functions and only counts annotations (no image copying). The methods tried were random, chronological and coverage, with whole days or 6-hour blocks, and up to 40 seeds each.
1. **chronological:** latest blocks become test.
2. **random:** shuffled blocks.
3. **coverage:** blocks are added greedily for the classes they bring, and each class keeps at least 30% of its annotations in train.

**Trade-offs**
- chronological: realistic ("predict the future"), but val covered only 3 classes.
- random: varies a lot by seed. One seed left a class with no training data. Seed 31 was the best random split (6 scorable test classes), but it put 100 of the 117 `object` annotations into val.
- coverage: every class stays in train. Different seeds trade val coverage against test coverage. The instructor's split (seed 1) has only 3 classes in val with ≥10 annotations.
- rov comes from a single 6-hour block, so no split can place it in val or test.

**Choice:** coverage, 6-hour blocks (`--divisions 4`), seed 34. It gives 2049 / 269 / 222 images and 5014 / 305 / 292 annotations. The test set has ≥10 annotations for 7 classes, including the only usable cage examples (20). Fish appears in every set (96–97 in val and test), and train keeps the large classes intact (cephalopod 640). Cost: val scores only 4 classes well, so `best.pt` is chosen mainly on fish, seal, jellyfish and diver. Diver is missing from test.
