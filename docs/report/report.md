# Project 5: Recognition using Deep Networks

**Supriya Kotturu** · CS 5330 Computer Vision · Northeastern University · Fall 2026


## 1. Project overview

In this project, I built a CNN for digit recognition and tested it on my own handwriting. I ran into issues where I thought using a marker would've made things easier. I looked at the first layer's filters and how they act as edge detectors that pick out the strokes of the digits, and I built a transformer version of the same network. Then I fine-tuned YOLO on underwater footage. One of the interesting results was learning what vanishing gradients mean, when I used a sigmoid function in the middle of the network. I also found that a fixed bank of Gabor filters works as well as the learned first layer. Real data taught me that it's never split evenly, like the MNIST dataset is. Splitting the dataset also needs us to think about what the outcome should be. If we want more accuracy, having more training data than test data helps the model be more precise in its recognition. But if we want the model to detect variety over accuracy, it's better to find the right coverage, which splits the dataset so that every class is represented.

---

## 2. Task 1: Build and train a network to recognize digits

### 1A. The MNIST test set

![First six MNIST test digits](../../outputs/figures/task1a_first_six.png)

*Figure 1. The first six digits of the MNIST test set. The test set isn't shuffled, so the same six appear every run. MNIST digits are white strokes on a black background, 28 × 28 pixels.*

I normalize the inputs with the training set's pixel mean (0.1307) and standard deviation (0.3081). I compute both from the 60,000 training images only, so nothing about the test set leaks into preprocessing. After normalizing, the background is about −0.42 instead of 0, so the weights on background pixels still get gradient updates during training.

### 1B. Network architecture

![Network diagram](../diagrams/task1b_network.png)

*Figure 2. The CNN. Two convolution blocks extract features: 10 and then 20 filters of size 5 × 5, each followed by 2 × 2 max pooling and ReLU, with 50% dropout after conv2. A two-layer classifier then maps the 320 features to 10 log-probabilities. Each 5 × 5 convolution without padding shrinks the image by 4 pixels (28 → 24, 12 → 8).*

### 1C. Training

I trained the network for 5 epochs with SGD (learning rate 0.01, momentum 0.5), batch size 64 and negative log-likelihood loss. After each epoch I evaluated it on both the training and test sets.

![Training and test loss](../../outputs/figures/task1c_loss.png)

*Figure 3. Training loss per batch (blue) and test loss after each epoch (red), against the number of training examples seen.*

![Training and test accuracy](../../outputs/figures/task1c_accuracy.png)

*Figure 4. Training and test accuracy per epoch. Epoch 0 is the untrained network, close to the 10% chance level.*

| Epoch | Train accuracy | Test accuracy |
|---|---|---|
| 0 | 6.7% | 6.6% |
| 1 | 96.0% | 96.3% |
| 2 | 97.2% | 97.3% |
| 3 | 98.0% | 98.1% |
| 4 | 98.2% | 98.4% |
| 5 | 98.5% | **98.6%** |

Test accuracy tracks training accuracy closely, so the network isn't overfitting after 5 epochs.

### 1D–E. Saving, reloading and testing on the first 10 test digits

I saved the trained weights to a file. A separate program rebuilds the network, loads the weights, switches to evaluation mode (which turns dropout off), and classifies the first 10 test images.

| # | Output values (log-probabilities for digits 0–9) | Predicted | Label |
|---|---|---|---|
| 0 | −10.03 −10.39 −5.97 −6.48 −13.63 −10.23 −19.41 **−0.01** −9.71 −6.15 | 7 | 7 |
| 1 | −7.45 −6.38 **−0.00** −8.59 −16.36 −13.35 −10.37 −14.24 −8.59 −19.14 | 2 | 2 |
| 2 | −7.49 **−0.01** −6.96 −9.09 −5.41 −8.31 −6.38 −5.48 −6.35 −7.84 | 1 | 1 |
| 3 | **−0.00** −12.50 −7.56 −11.85 −10.90 −9.32 −6.96 −9.82 −10.43 −8.27 | 0 | 0 |
| 4 | −10.53 −9.40 −10.28 −11.04 **−0.01** −9.92 −9.55 −7.27 −10.01 −5.12 | 4 | 4 |
| 5 | −9.59 **−0.00** −9.78 −11.58 −6.17 −11.17 −9.17 −6.73 −7.77 −9.19 | 1 | 1 |
| 6 | −15.48 −7.39 −11.27 −14.94 **−0.00** −10.32 −11.95 −9.04 −6.07 −6.70 | 4 | 4 |
| 7 | −9.44 −9.25 −8.60 −5.33 −4.76 −5.03 −12.30 −7.39 −5.92 **−0.02** | 9 | 9 |
| 8 | −7.50 −12.79 −10.37 −12.11 −11.13 **−0.01** −5.06 −12.06 −8.77 −6.75 | 5 | 5 |
| 9 | −12.03 −16.13 −10.70 −9.44 −6.26 −9.92 −16.52 −5.50 −6.35 **−0.01** | 9 | 9 |

All 10 are correct. The outputs are log-probabilities, so a value near 0 means a probability near 1. The least confident one is row 7 (a 9), whose second choice is 4 at −4.76 (about 1%). Mixing up 4 and 9 is a well-known MNIST confusion.

![Predictions for the first nine test digits](../../outputs/figures/task1e_predictions.png)

*Figure 5. The first nine test digits, with the network's prediction above each.*

### 1F. My own handwriting

I wrote the digits 0–9 on white paper and took a photo. My preprocessing program then:

1. rotates the photo upright;
2. finds the ink with an adaptive (local) threshold, which handles the uneven lighting and ignores faint pencil marks showing through the paper;
3. finds one bounding box per digit, skipping specks, the paper edge and shadow;
4. thickens the strokes;
5. centers each digit in a 20 × 20 box inside a 28 × 28 image, white on black like MNIST;
6. normalizes with the same mean and standard deviation as training.

![Handwritten digits and predictions](../../outputs/figures/task1f_handwritten.png)

*Figure 6. My handwritten digits after preprocessing, with predictions. 9 of 10 are correct.*

The training data doesn't have enough crossed 7s for the network to recognize mine, so it read my 7 as a 9. MNIST was written mostly by American Census Bureau employees and high-school students, who rarely cross their 7s. I also used a thin ballpoint pen instead of the thick marker the task suggests, so the program thickens the strokes using dilation.

---

## 3. Task 2: Examine the network

The model printout shows the layers `conv1`, `conv2`, `dropout`, `fc1` and `fc2`. The first layer's weights have shape **[10, 1, 5, 5]**: 10 filters, 1 input channel, each 5 × 5.

### 2A. The first-layer filters

![conv1 filters](../../outputs/figures/task2a_filters.png)

*Figure 7. The 10 learned 5 × 5 filters of conv1. Yellow is positive, purple is negative.*

### 2B. The effect of the filters

![Filters applied to the first training image](../../outputs/figures/task2b_filter_effects.png)

*Figure 8. Each filter (left) applied with OpenCV's filter2D to the first training image, a 5 (right).*

The results make sense given the filters. Each one responds to a stroke direction or a stroke edge:

- **Filter 9** (positive on top, negative below) lights up the top edges of horizontal strokes and darkens their bottom edges.
- **Filter 8** (positive on the left) responds to vertical edges.
- **Filters 3 and 6** have diagonal bands and pick out the 5's diagonal stroke.
- **Filter 4** is mostly negative, so it gives an inverted copy of the digit.
- **Filters 0 and 1** have a positive center and mostly act as blurs that brighten the stroke.

filter2D computes correlation, the same operation as PyTorch's Conv2d (neither one flips the kernel), so these images match what the network actually computes.

---

## 4. Task 3: The transformer network

I replaced the convolution layers with a Vision Transformer, using the provided template's default settings:

| Setting | Value |
|---|---|
| Patches | 4 × 4 with stride 2, overlapping, giving 169 tokens |
| Token size | 48 |
| Encoder | 4 layers, 8 attention heads, MLP size 128 |
| Dropout | 0.1 |
| Pooling | Mean of all tokens |
| Training | AdamW, learning rate 0.001, 15 epochs |

Each patch becomes a token through one linear layer. A learned positional embedding is added because attention by itself has no idea where a patch came from. The template defined the initialization for this embedding but never called it, so the embedding started as all zeros. I added the missing call.

![Transformer accuracy](../../outputs/figures/task3_accuracy.png)

*Figure 9. Transformer training and test accuracy per epoch.*

| | Transformer | CNN (Task 1) |
|---|---|---|
| Final test accuracy | **98.70%** (15 epochs) | 98.58% (5 epochs) |
| Final train accuracy | 99.28% | 98.52% |
| Time per epoch (RTX 4060) | ~48 s | a few seconds |

The transformer matches the CNN, but it needs three times as many epochs and about ten times as long per epoch. Its bigger gap between training and test accuracy suggests mild overfitting. The CNN has assumptions built in that suit images: nearby pixels matter together, and the same pattern can show up anywhere. The transformer has to learn these from the data.

---

## 5. Task 4: Designing my own experiment

### 4A. Plan

| | |
|---|---|
| Dataset | Fashion MNIST (harder than digits, so there's more room to see differences) |
| Network | The Task 1 CNN with its settings exposed as parameters |
| Search | Round-robin: hold the other settings at their current best, sweep one setting, keep its best value, move on to the next. Two full rounds. |
| Training | 3 epochs per configuration |
| Metrics | Validation accuracy (used to pick winners), test accuracy (reported only), training time per epoch |

| Dimension | Values tried |
|---|---|
| Number of conv filters (conv1/conv2) | 5/10, 10/20, 20/40, 32/64, 64/128 |
| Dropout rate | 0, 0.1, 0.25, 0.5, 0.7 |
| Hidden nodes in fc1 | 25, 50, 100, 200, 400 |
| Batch size | 16, 32, 64, 128, 256 |
| Activation function | ReLU, sigmoid, tanh, GELU, leaky ReLU |
| Output head (tested once, on the best configuration) | log-softmax only; ReLU then log-softmax; sigmoid then log-softmax |

I picked winners on a held-out validation set, not on the test set. Picking on the test set would make the final test score look better than it really is.

I ran the whole sweep on two data splits to see how much training-set size matters:

- **50,000 / 10,000 / 10,000** (train / validation / test)
- **30,000 / 10,000 / 30,000**

That's 82 trained networks in total.

### 4B. Hypotheses (written before running)

**H1. Sigmoid as the hidden activation**
> The gradients above 0.25 are ignored/disappeared. So by the end of it, it should have disappearing gradients and lose all the weights by conv 3.

**H2. ReLU applied to the output scores before log_softmax**
> None tbh. The output will just be a percent or a decimal instead of a number because sigmoid is the one which converts the signals into one output. This means we'll have an array of all the output images with their confidence the network has about that image.

**H3. Training on 30k instead of 50k images**
> (a) With 30k training, the data might be too little for the network to learn.
> (b) Yes, there will be changes [in the winning settings]. The variance and bias both may be high.

In short:

- **H1:** vanishing gradients, so sigmoid learns much worse than ReLU.
- **H2:** no change in accuracy.
- **H3:** (a) lower accuracy; (b) the winning settings change.
- **Other dimensions:** more filters helps and then levels off; moderate dropout is best and 0.7 underfits; fc1 size has little effect; bigger batches are faster but less accurate for a fixed number of epochs.

### 4C. Results

![Sweep results, 50/10/10 split](../../outputs/figures/task4_dimensions_50-10-10.png)

*Figure 10. Round-1 sweep of each dimension (50k/10k/10k split). Bars show validation accuracy; the orange line shows seconds per epoch.*

| Configuration | Validation | Test |
|---|---|---|
| Baseline (Task 1 settings) | 84.85% | 84.80% |
| Best, 50k training images (64/128 filters, dropout 0.5, fc1 400, batch 16, leaky ReLU) | 90.10% | **89.54%** |
| Best, 30k training images (same except fc1 200) | 88.64% | **88.72%** |

| Dimension | Result | Hypothesis |
|---|---|---|
| Activation | Sigmoid 70.3%, tanh 83.8%, GELU 88.9%, ReLU 89.7%, leaky ReLU 90.1%. The biggest effect of any dimension. After one epoch, sigmoid was still at 10% (chance). | **H1 supported** |
| Output head | Log-softmax only 90.1%, ReLU first 89.4%, sigmoid first 77.9% | **H2 roughly holds for ReLU** (−0.7 points) but fails for sigmoid (−12 points) |
| Batch size | 89.7% at batch 16, falling to 82.4% at 256. Time per epoch drops from 12.7 s to 1.6 s. | Supported |
| Filters | 81.5% at 5/10, rising to 87.5% at 64/128, flat in the middle. Time per epoch barely changed. | Accuracy part supported; time part not |
| Dropout | 86.7–87.5%; best at 0.5; 0.7 is nearly as good | "0.7 underfits" not supported at 3 epochs |
| fc1 nodes | 87.0–87.6%, no trend | Supported (little effect) |
| Training-set size | Best test accuracy 89.5% → 88.7% (−0.8 points); winning settings almost the same | **H3a partly supported** (a smaller drop than I expected); **H3b not supported** |

Why these results:

- **Sigmoid in the hidden layers:** its slope is at most 0.25, and the gradient gets multiplied by that at each of the three layers it passes back through. At most about 1.6% of the signal reaches conv1, so the early layers barely learn. Tanh's slope goes up to 1.0, which is why it lands between sigmoid and ReLU.
- **Sigmoid on the output scores:** all 10 scores get squeezed into (0, 1). Softmax can then give the correct class at most about 23%, so the network can never become confident. ReLU only sets negative scores to 0, and the correct class's score can still grow without limit.
- **Batch size:** with a fixed 3 epochs, batch 16 makes 16 times as many weight updates as batch 256.
- **Training-set size:** removing dropout hurt more with 30k training images (−2.8 points compared with dropout 0.5) than with 50k (−0.7). With less data the network overfits more easily, so regularization matters more.

I was surprised that removing dropout hurt more with the smaller (30k) training set than with the 50k one.

---

## 6. Task 5: YOLO object detection on the Marine Situ data

### 5A. Building the training, validation and test sets

The seattle-aquarium-pier dataset has 2,540 images (1920 × 1080) with 5,611 annotations in 10 categories, from 83 recording sessions over 32 days. Consecutive frames are nearly identical. If I split individual images at random, near-copies would end up in both training and test, and the test score would be inflated. So I grouped the images into **6-hour time blocks** and assigned each block whole to one set.

I compared the three provided split methods with both block sizes (whole days and 6-hour blocks) and up to 40 random seeds. To keep this fast, I only counted annotations instead of copying images.

- **Chronological** (the latest blocks become test): validation covered only 3 categories.
- **Random:** results varied a lot between seeds, and one seed left a category with no training examples at all.
- **Coverage** (blocks are picked to fill in missing categories, and at least 30% of each category stays in training): every category stayed in training.

I chose **coverage with 6-hour blocks, seed 34**.

| Category | Train | Val | Test | Total |
|---|---|---|---|---|
| fish | 2937 | 97 | 96 | 3130 |
| cephalopod | 640 | 4 | 23 | 667 |
| seal | 366 | 85 | 49 | 500 |
| jellyfish | 398 | 51 | 13 | 462 |
| bird | 214 | 1 | 47 | 262 |
| crustacea | 125 | 1 | 35 | 161 |
| rov | 150 | 0 | 0 | 150 |
| diver | 59 | 58 | 0 | 117 |
| object | 105 | 3 | 9 | 117 |
| cage | 20 | 5 | 20 | 45 |
| **Annotations** | 5014 | 305 | 292 | 5611 |
| **Images** | 2049 | 269 | 222 | 2540 |

*Table: annotations per category in each set (coverage method, 6-hour blocks, seed 34).*

Why this split:

- Its test set has at least 10 examples of 7 categories, more than any other candidate, including the only usable cage examples.
- Fish shows up in every set.
- Training keeps the large categories intact.

The trade-offs:

- Validation only has enough examples to score 4 categories, so Ultralytics picks its "best" weights mostly on fish, seal, jellyfish and diver.
- Diver has no test examples.
- All the rov footage comes from one 6-hour block, so no split could put rov in validation or test.

What mattered most to me was being able to test the model on as many kinds of animals as possible. After running the Coverage function with seeds from 1 to 40 (Claude suggested that the outcomes are mostly repeated) I picked the split whose test set covers the most categories (7), even though its validation set only covers 4 well.

### 5B. Training the YOLO model

| Setting | Value | Why |
|---|---|---|
| Model | YOLO11n, pre-trained | Smallest size; fast to fine-tune on an 8 GB laptop GPU |
| Image size | 960 | The images are 1920 wide. At 640, small fish would be only a few pixels across. |
| Epochs | 20 | |
| Mosaic augmentation | First 10 epochs, then off | Mosaic adds variety, but its images don't look like real camera frames. Turning it off for the last 10 epochs lets the model finish on realistic images. |
| Batch size | 8 | Fits in GPU memory at image size 960 |
| Weights evaluated | best.pt (best validation score) | |

Training took about 20 minutes on my RTX 4060 laptop GPU (about 55 seconds per epoch). My first two attempts crashed on Windows because each data-loader worker reserves several GB of memory. Dropping to 2 workers fixed it.

![YOLO training curves](../../outputs/figures/task5_training_curves.png)

*Figure 11. YOLO training losses and validation metrics per epoch. Mosaic augmentation was switched off from epoch 11.*

**Results (best.pt, evaluated on each set):**

| Category | Train instances | Train mAP50 | Train mAP50-95 | Test instances | Test mAP50 | Test mAP50-95 |
|---|---|---|---|---|---|---|
| **all** | 5014 | **0.887** | 0.690 | 292 | **0.305** | 0.201 |
| seal | 366 | 0.958 | 0.782 | 49 | **0.816** | 0.621 |
| fish | 2937 | 0.962 | 0.685 | 96 | 0.565 | 0.235 |
| bird | 214 | 0.974 | 0.767 | 47 | 0.473 | 0.380 |
| jellyfish | 398 | 0.946 | 0.739 | 13 | 0.296 | 0.187 |
| cage | 20 | 0.449 | 0.411 | 20 | 0.241 | 0.166 |
| crustacea | 125 | 0.806 | 0.590 | 35 | 0.045 | 0.020 |
| cephalopod | 640 | 0.919 | 0.620 | 23 | 0.000 | 0.000 |
| object | 105 | 0.979 | 0.808 | 9 | 0.000 | 0.000 |
| diver | 59 | 0.888 | 0.708 | 0 | – | – |
| rov | 150 | 0.987 | 0.787 | 0 | – | – |

*The validation mAP50 for best.pt was 0.345.*

What the results show:

- **There's a big gap between train and test** (mAP50 0.887 vs 0.305). The model memorizes the recording sessions it saw. The same species filmed in a different session, with different lighting, water clarity or camera position, is much harder.
- **Seal and fish transfer well.** Seal reaches 0.816 on test and fish 0.565. Both have lots of examples spread across many sessions.
- **Cephalopod scores 0 on test even with 640 training examples.** Most of its training annotations come from a few sessions, so the model probably learned what those particular scenes look like rather than the animal itself. This is the time-correlation problem from 5A showing up in the results.
- **mAP50 is much higher than mAP50-95 for fish** (0.565 vs 0.235). The model finds the fish but places the boxes loosely. Fish are small at this resolution, so being off by a few pixels matters a lot.
- **best.pt came from epoch 9,** while mosaic was still on. Validation mAP50 jumped around a lot from epoch to epoch (between 0.18 and 0.35), because validation only has enough examples to score 4 categories well. This is the assignment's warning that "best" can be best partly by chance.

![Sample validation predictions](../../outputs/figures/task5_val_predictions.jpg)

*Figure 12. Predictions on validation images. Fish and divers are found, but the model keeps predicting "seal" at the same top-left spot in many frames from one session, which looks like a false positive on a fixed part of that camera's view.*

![A bird labeled as a seal](../../outputs/figures/task5_bird_as_seal.jpg)

*Figure 13. A test image where the annotators labeled a bird, but the model predicts "seal" (confidence 0.48). Underwater, a diving bird is a dark, rounded blob, which is roughly what a seal looks like to the model.*

I report **mAP50** as the main metric and show mAP50-95 next to it. Many of the animals, especially fish, are only a few pixels across, so a box that is off by a few pixels fails the strict overlap thresholds in mAP50-95 even when the model has clearly found the animal. mAP50 tells me whether the model finds and labels the animals; mAP50-95 tells me how tightly it places the boxes. I also report per-category scores, because the overall mAP is an average over categories: object, with 9 test examples, counts as much as fish with 96, so one rare category can pull the overall number down a lot.

---

## 7. Extensions

### Extension 1: more dimensions in the Task 4 experiment

The task asked for at least three dimensions. I swept five (filters, dropout, fc1 size, batch size, activation), plus two extra experiments:

- **Output head:** what happens when ReLU or sigmoid is applied to the final scores.
- **Training-set size:** the whole sweep repeated on a second data split (30k / 10k / 30k).

In total I trained 82 networks; the results are in Section 5.

### Extension 2: a fixed Gabor filter bank as the first layer

I replaced conv1's 10 learned filters with 10 hand-designed **Gabor filters**: 5 orientations (0°, 36°, 72°, 108°, 144°) × 2 phases. The *even* phase responds to lines and bars; the *odd* phase responds to edges. I shifted each filter to zero mean, so it ignores flat regions, and scaled it to the same size as the learned filters. Then I **froze** conv1 and trained the rest of the network with exactly the Task 1 settings (5 epochs, SGD, same seed). A check after training confirmed that conv1 hadn't changed.

![Gabor filter bank](../../outputs/figures/ext_gabor_filters.png)

*Figure 14. The Gabor bank: top row even (line) filters, bottom row odd (edge) filters. Left, the five filters; right, each one applied to the first training image, in the same order.*

![Learned vs Gabor accuracy](../../outputs/figures/ext_gabor_accuracy.png)

*Figure 15. Test accuracy per epoch, learned conv1 (Task 1) vs fixed Gabor conv1.*

| First layer | Test accuracy after 1 epoch | Test accuracy after 5 epochs |
|---|---|---|
| Learned (Task 1) | 96.25% | 98.58% |
| **Fixed Gabor** | **97.45%** | **98.92%** |

The hand-designed first layer did slightly better and learned faster in the first epoch, because its filters were useful from the start. This fits with Task 2, where the learned filters also turned out to be rough oriented edge detectors. On MNIST, the later layers can build digit features from any reasonable set of edge detectors, so learning conv1 adds little. The 0.3-point gap comes from a single run, so it's within noise. The safe conclusion is "no worse", not "better".

### Extension 3: YOLO design decisions (which weights, which split)

I wanted to answer two questions:

1. **best.pt vs last.pt.** Ultralytics keeps the epoch with the highest validation mAP50-95. With a small validation set, is that epoch really better on test than the final one?
2. **Coverage s34 vs random s31.** Random s31 was the strongest random-split candidate from 5A. It has a bigger, fish-heavy test set (494 fish), but it puts 100 of the 117 `object` annotations into validation.

I trained a second model on the random s31 split with exactly the same settings, then evaluated both checkpoints of both runs on all three sets using the provided scoring code. The random-split run crashed once at epoch 11, when Ultralytics rebuilds its data loader to turn mosaic off, because the machine ran out of memory. I retrained it from scratch without worker processes instead of resuming, so its learning-rate schedule matches the first run.

| Run | Weights | Epoch | Train mAP50 | Val mAP50 | **Test mAP50** | Test mAP50-95 |
|---|---|---|---|---|---|---|
| Coverage s34 | best.pt | 9 | 0.887 | 0.345 | 0.305 | 0.201 |
| Coverage s34 | last.pt | 20 | 0.953 | 0.285 | **0.336** | 0.230 |
| Random s31 | best.pt | 18 | 0.932 | 0.523 | 0.371 | 0.272 |
| Random s31 | last.pt | 20 | 0.939 | 0.398 | **0.423** | 0.321 |

| Test mAP50 by category (last.pt) | Coverage s34 | Random s31 |
|---|---|---|
| seal | **0.938** (49) | 0.108 (19) |
| fish | 0.613 (96) | **0.896** (494) |
| cephalopod | 0.000 (23) | **0.579** (40) |
| jellyfish | 0.440 (13) | 0.583 (54) |
| bird | **0.417** (47) | 0.180 (61) |
| crustacea | 0.030 (35) | 0.193 (35) |
| cage | 0.252 (20) | – (0) |
| object | 0.000 (9) | – (0) |

*Numbers in brackets are the number of test instances.*

**1. last.pt beat best.pt on test in both runs**, by 3 points (coverage) and 5 points (random). In both runs the "best" checkpoint had the higher validation score but the lower test score. So validation mAP didn't predict test mAP, which is exactly the assignment's warning that the best epoch can be best partly by chance. In the coverage run, best.pt also came from epoch 9, before mosaic was turned off, so it missed the 10 epochs of training on realistic frames. With small validation sets, the last epoch is the safer default.

**2. I can't rank the two splits by their overall test mAP.** Random s31's 0.423 looks better than coverage's 0.336, but the two test sets measure different things:

- Random s31's test set is dominated by fish (494 instances, where the model scores 0.90).
- It has no cage or object examples, the two hardest categories. Coverage's test set includes them, and they score 0.25 and 0.
- Per-category scores swing far more between splits than between checkpoints. Seal is 0.94 with one split and 0.11 with the other; cephalopod is 0.00 with one and 0.58 with the other. The model learned these categories equally well both times (train mAP50 above 0.9). What changed is *which recording sessions* ended up in test.

So on data like this, the choice of split changes the evaluation more than the choice of checkpoint does. A single test number says as much about which sessions landed in the test set as it does about the model. A more honest estimate would average over several session-level splits, i.e. cross-validation by recording session.

---

## 8. Reflection

Before this, I had no idea what a vanishing gradient was, or why a neural network is built the way it is. In this project I learnt that convolutional networks are built on filters, and these filters help us convert any image into a feature vector. Neural networks are also non-linear functions, which help us fit the data. Imagine splitting the data with a straight line (a linear equation) versus a slightly curved line, which separates it more precisely. A neural network helps us draw these lines. Task 5 taught me that real data is messy. Handling data is tedious and not the exciting part of ML, but if missing values, outliers and noise aren't handled properly, the results are skewed, and the error is hard to spot. If I did this again, I would focus more on reading the docs and taking time to understand the functions I use, rather than rushing through the tutorial and using AI for help. With the semester coming to an end and a lot of assignments due, it was tempting to rush, but that gives me a false sense of completion. I think learning through tutorials and code-alongs works better for me. When I looked at the model's predictions, it marked an animal as a "seal" even though it was evidently a bird (Figure 13), which made me laugh. It also made me realize that a neural network is not a black box that I can't figure out. I felt the same in Project 2, detecting objects on a 2D surface, where the program labels an object if it matches the shape. It also makes me feel how far we've come in this space in such a short time.

---

## 9. Acknowledgements

- **Tutorials:** the PyTorch "Learn the Basics" tutorial and Gregor Koehler's "MNIST Handwritten Digit Recognition in PyTorch" (nextjournal) for the Task 1 network and training loop.
- **Provided materials:** the course provided the NetTransformer template (Bruce A. Maxwell and Andy Zhao) and the Task 5 scripts `coco2yolo-v2.py`, `category_statistics.py` and `train_yolo.py` (Bruce A. Maxwell). I fixed a Windows path bug in `category_statistics.py` that made every count zero.
- **Libraries:** PyTorch, torchvision, OpenCV, matplotlib, Ultralytics YOLO. Datasets: MNIST, Fashion MNIST, and the Marine Situ seattle-aquarium-pier data.
- **AI assistance: Claude** (Anthropic's AI assistant, used through Claude Code) acted as a tutor and pair programmer.
  - **I typed, with Claude explaining each part:** the CNN class, the data loading and normalization code (including computing the mean and standard deviation from the data), the Task 1 training and plotting code, and the transformer's forward method.
  - **Claude wrote:** the Task 1E evaluation program, the handwritten-digit preprocessing (Task 1F), the Task 2 analysis program, the Task 3 training program, the Task 4 sweep (including the configurable CNN and GPU data loading), the Task 5 split-comparison program, the two extension programs (Gabor first layer; YOLO weight and split comparison), the network diagram, and the first draft of this report's non-personal sections, which Claude then revised into first person at my request.
  - **I made the design decisions** (recorded in `docs/decisions.md`): the project layout, which settings to sweep, the 30/10/30 split comparison, and the Task 5 dataset split. The overview, the hypotheses, the 1F and Task 4 comments, my split choice in 5A, and the reflection are my own words; Claude edited them for grammar only. Claude drafted the 5B paragraph on which metric to report.
