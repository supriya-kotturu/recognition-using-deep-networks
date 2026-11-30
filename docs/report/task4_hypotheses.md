# Task 4 hypotheses (recorded 2026-11-29, before any sweep results were seen)

Supriya's predictions, verbatim:

**H1. Sigmoid as the hidden activation**
> The gradients above 0.25 are ignored/disappeared. So by the end of it, it should have disappearing gradients and lose all the weights by conv 3.

(Prediction: vanishing gradients, so the sigmoid network learns much worse than ReLU.)

**H2. ReLU applied to the output logits before log_softmax**
> None tbh. The output will just be a percent or a decimal instead of a number because sigmoid is the one which converts the signals into one output. This means we'll have an array of all the output images with their confidence the network has about that image.

(Prediction: no accuracy change.)

**H3. Training on 30k instead of 50k images (30/10/30 vs 50/10/10 split)**
> (a) With 30k training, the data might be too little for the network to learn.
> (b) Yes, there will be changes [in the winning settings]. The variance and bias both may be high.

**Other dimensions** (from the plan agreed before running):
- Conv filters: accuracy rises, then levels off, while training time keeps growing.
- Dropout: moderate dropout is best; 0.7 underfits.
- fc1 hidden nodes: small effect once capacity is enough.
- Batch size: larger batches train faster per epoch but reach lower accuracy within a fixed 3 epochs (fewer weight updates).
