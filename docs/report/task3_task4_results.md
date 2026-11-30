# Task 3 and Task 4 results (draft notes for the report)

## Task 3: Vision Transformer, default template config (MNIST)

Patch 4, stride 2 (169 tokens), embed dim 48, depth 4, 8 heads, MLP 128, dropout 0.1, mean pooling, AdamW lr 1e-3, 15 epochs, batch 64.

| | Transformer (15 epochs) | CNN, Task 1 (5 epochs) |
|---|---|---|
| Final test accuracy | **98.70%** | 98.58% |
| Final train accuracy | 99.28% | 98.52% |
| Time per epoch (RTX 4060) | ~48 s | a few seconds |

- The transformer matches the CNN, but it needs 3× the epochs and roughly 10× the time per epoch.
- The train-test gap (0.6 points) is larger than the CNN's, which suggests mild overfitting.
- Test accuracy dips at epochs 6 and 11, probably noise from AdamW at a fixed learning rate.
- Source: `outputs/task3_epochs.csv`, `outputs/figures/task3_accuracy.png`

## Task 4: round-robin sweep of CNN settings (Fashion MNIST, 3 epochs per run)

- 5 dimensions × 5 values, 2 rounds, plus an output-head test at the end. That's 39 unique configs on the 50/10/10 split and 43 on the 30/10/30 split (82 trained networks in total).
- Winners were selected on **validation** accuracy; test accuracy was only reported.
- Sources: `outputs/task4_results_<split>.csv`, `outputs/figures/task4_dimensions_<split>.png`, logs in `outputs/runs/`.

### Best configuration

| Split | Filters | Dropout | fc1 | Batch | Activation | Val | Test |
|---|---|---|---|---|---|---|---|
| Baseline (Task 1 settings) | 10/20 | 0.5 | 50 | 64 | relu | 84.85% | 84.80% |
| 50/10/10 best | 64/128 | 0.5 | 400 | 16 | leaky_relu | 90.10% | **89.54%** |
| 30/10/30 best | 64/128 | 0.5 | 200 | 16 | leaky_relu | 88.64% | **88.72%** |

### Each dimension vs its hypothesis (50/10/10, round 1)

| Dimension | Range of val acc | What happened | Hypothesis |
|---|---|---|---|
| Filters | 81.5% (5/10) → 87.5% (64/128) | Big jump from 5/10 to 10/20, flat in the middle, another jump at 64/128. Time/epoch roughly flat: per-batch Python overhead dominates, not the convolutions | Accuracy part **supported** (no plateau within this range); time part **not supported** |
| Dropout | 86.7–87.5% | Best at 0.5; 0.7 barely worse; 0.0 worst. Under 1 point of spread | "0.7 underfits" **not supported** at 3 epochs; small effect overall |
| fc1 nodes | 87.0–87.6% | No trend, differences at noise level | **Supported** (small effect) |
| Batch size | 89.7% (16) → 82.4% (256) | Second-largest effect. With a fixed 3 epochs, batch 16 makes 16× more weight updates than batch 256. Time/epoch 12.7 s → 1.6 s | **Supported** |
| Activation | sigmoid 70.3%, tanh 83.8%, gelu 88.9%, relu 89.7%, leaky_relu 90.1% | Largest effect. In a 1-epoch smoke test, sigmoid stayed at **10% (chance)** | **H1 supported** (vanishing gradients) |
| Output head | none 90.1%, relu 89.4%, sigmoid 77.9% | ReLU on the logits costs 0.7 points; sigmoid costs 12 | **H2** ("no change") roughly holds for ReLU but fails badly for sigmoid |

### Why sigmoid hurts and ReLU on the logits doesn't

- **Sigmoid in the hidden layers:** each layer scales the gradient by at most 0.25, so conv1 receives at most about 1.6% of the signal. Tanh's maximum slope is 1.0, which is why it lands between sigmoid and ReLU.
- **Sigmoid on the logits:** every score is squashed into (0, 1). Softmax over 10 scores in (0, 1) can give the correct class at most e¹ / (e¹ + 9e⁰) ≈ **23%**. The loss can never get close to 0, so training keeps pushing on a ceiling it can't break through.
- **ReLU on the logits:** only negative scores are floored at 0. The correct class's score can still grow without limit, so softmax can still become confident. The cost is small.

### Training-set size (H3: 30k vs 50k training images)

- **(a)** Best test accuracy dropped from 89.54% to 88.72% (−0.8 points). That's lower, but far less than "too little to learn". **Partly supported.**
- **(b)** The winners were identical except for fc1 (200 vs 400, a dimension that showed no real trend). The winning settings did **not** change much. **Not supported.**
- Removing dropout hurt more with less data: 83.2% vs 86.0% for dropout 0.5 at 30k (−2.8 points), compared with 86.75% vs 87.5% at 50k (−0.7). That fits the variance idea: less data means more overfitting, so regularization matters more.
- Round 2 changed no winners on 50/10/10 and only fc1 on 30/10/30, so the round-robin search had converged.

### Limitations

- **3 epochs per run** favours small batches and fast learners. Rankings might change with longer training.
- **One seed per configuration.** Differences under about 0.5 points (dropout, fc1) are within noise.
- **Timings for 50/10/10 round 1 are confounded:** Task 3's transformer was training on the same GPU at the same time.
- **A round-robin search finds a local optimum.** Interactions between settings (for example filters × dropout) are only partly explored.
