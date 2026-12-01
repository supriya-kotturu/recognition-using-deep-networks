# Recognition using Deep Networks

This is Project 5 for CS 5330 Computer Vision at Northeastern University, Fall 2026. It covers five tasks:

1. Build a CNN in PyTorch that recognises MNIST digits (98.6% test accuracy) and test it on my own handwriting.
2. Look inside the trained network: visualise what its first layer learned and how those filters transform an image.
3. Replace the convolutions with a Vision Transformer (98.7% test accuracy).
4. Run an automated sweep of 82 network variants on Fashion MNIST to see which design choices matter. Accuracy went from 84.8% to 89.5%; the choice of activation function had the biggest effect.
5. Fine-tune a YOLO detector on underwater footage from Marine Situ. With video data, the hard part is building train, validation and test sets that don't leak near-identical frames between them.

## Submission details

| | |
|---|---|
| **Name** | Supriya Kotturu |
| **Group members** | None (individual submission) |
| **Time travel days used** | ✍️ _0 (update if you use any)_ |
| **Videos** | None |
| **Report** | `report.pdf` (source: [docs/report/report.md](docs/report/report.md)) |
| **Operating system and IDE** | Windows 11, VS Code; Python 3.14, PyTorch 2.14 (CUDA 13.0); NVIDIA RTX 4060 Laptop GPU (8 GB) |

## Results at a glance

| Task | What was done | Headline result |
|---|---|---|
| 1 | CNN on MNIST, plus my handwritten digits | **98.58%** test accuracy; 9/10 handwritten digits correct |
| 2 | Visualise the conv1 filters and apply them with OpenCV | The filters act as edge and blob detectors |
| 3 | Vision Transformer in place of the CNN | **98.70%** test accuracy (15 epochs) |
| 4 | Round-robin sweep of 5 settings × 5 values, on 2 data splits | **84.8% → 89.5%**; sigmoid hidden layers reach only 70.3% |
| 5 | YOLO11n on the Marine Situ seattle-aquarium-pier data, split by 6-hour time blocks | Test mAP50 **0.305** (train 0.887); seal 0.816 |

<p align="center">
  <img src="outputs/figures/task1f_handwritten.png" width="720" alt="My handwritten digits with the CNN's predictions"><br>
  <img src="outputs/figures/task4_dimensions_50-10-10.png" width="720" alt="Task 4 sweep: validation accuracy and time per epoch for each setting">
</p>

## Architecture

```mermaid
%%{init: {'theme': 'base', 'themeVariables': {'background': '#ffffff', 'primaryTextColor': '#222222', 'lineColor': '#555555', 'edgeLabelBackground': '#ffffff', 'clusterBkg': '#fafafa', 'clusterBorder': '#bbbbbb', 'fontFamily': 'Segoe UI, Helvetica, Arial, sans-serif'}}}%%
flowchart LR
    subgraph DATA["Data (downloaded, git-ignored)"]
        MN["MNIST and<br/>Fashion MNIST"]:::data
        MS["Marine Situ<br/>COCO JSON + images"]:::data
        HW["handwriting photo"]:::data
    end

    subgraph PKG["src/recognition (shared package)"]
        D["data.py<br/>normalized loaders,<br/>GPU tensor batches"]:::lib
        M["models.py<br/>NeuralNetwork, ConfigurableCNN"]:::lib
        T["transformer.py<br/>NetTransformer"]:::lib
        E["engine.py<br/>train_epoch / evaluate"]:::lib
    end

    subgraph TASKS["scripts/ (one entry point per task)"]
        T1["Task 1: train, evaluate,<br/>handwriting"]:::task
        T2["Task 2: examine filters"]:::task
        T3["Task 3: transformer"]:::task
        T4["Task 4: sweep"]:::task
        T5["Task 5: compare splits,<br/>build dataset, train YOLO"]:::task
        X1["Extension: frozen<br/>Gabor conv1"]:::ext
        X2["Extension: best.pt vs last.pt,<br/>two splits"]:::ext
    end

    subgraph OUT["Outputs (committed)"]
        W["models/<br/>*.pth, YOLO best.pt"]:::out
        F["outputs/<br/>figures, CSVs"]:::out
        R["docs/report<br/>report.pdf"]:::out
    end

    MN -- "tensors" --> D
    HW -- "photo" --> T1
    MS -- "annotations" --> T5
    D -- "batches" --> E
    M -- "networks" --> E
    T -- "network" --> E
    E -- "train / eval" --> T1 & T3 & T4 & X1
    M -- "trained conv1" --> T2
    T5 -- "YOLO dataset" --> X2
    T1 & T3 & T5 -- "weights" --> W
    T1 & T2 & T3 & T4 & T5 & X1 & X2 -- "plots, tables" --> F
    F -- "figures" --> R

    classDef data fill:#e8e8e8,stroke:#888,color:#222
    classDef lib fill:#cfe2ff,stroke:#5b8def,color:#222
    classDef task fill:#d4f4dd,stroke:#4caf6a,color:#222
    classDef ext fill:#f9d5e5,stroke:#c2577f,color:#222
    classDef out fill:#fff3c4,stroke:#d4a017,color:#222

    style DATA fill:#f5f5f5,stroke:#aaaaaa,color:#222
    style PKG fill:#eef4ff,stroke:#8fb1f0,color:#222
    style TASKS fill:#effaf2,stroke:#86cf9b,color:#222
    style OUT fill:#fffaf0,stroke:#e6c35c,color:#222
```

Code shared by several tasks lives in one package, so every task uses the same model definitions and training loops. Each task script follows the required structure: a file header, a comment on each function, a `main(argv)` function, and an `if __name__ == "__main__"` guard. Design decisions, with the options considered and their trade-offs, are recorded in [docs/decisions.md](docs/decisions.md).

Static copy: [docs/diagrams/architecture.png](docs/diagrams/architecture.png) (source: [architecture.mmd](docs/diagrams/architecture.mmd)). Extensions are in pink.

The network architecture diagram is in [docs/diagrams/task1b_network.png](docs/diagrams/task1b_network.png) (Mermaid source: [task1b_network.mmd](docs/diagrams/task1b_network.mmd)).

## Repository layout

```
src/recognition/     shared package: data loading, models, transformer, train/eval loops
scripts/             one script per task (task1_train.py … task4_experiment.py), plus ext_gabor.py
scripts/task5_yolo/  provided YOLO scripts, plus compare_splits.py and compare_weights.py
tests/               pytest checks
models/              trained weights (mnist_cnn.pth, mnist_transformer.pth, marinesitu_yolo11n_best.pt)
outputs/             report figures, result CSVs and printed tables (outputs/runs is git-ignored)
docs/                decisions.md, report/, diagrams/
data/                datasets (git-ignored; downloaded on first run)
```

## Build and run

Requires [uv](https://docs.astral.sh/uv/). `pyproject.toml` installs the CUDA 13.0 build of PyTorch.

```sh
uv sync                                   # tasks 1-4 (add --group yolo for task 5)
source .venv/Scripts/activate             # Windows Git Bash / zsh; use .venv/bin/activate on macOS/Linux

python scripts/task1_train.py             # 1A-D: train the CNN, save plots and models/mnist_cnn.pth
python scripts/task1_eval.py              # 1E: reload it and predict the first 10 test digits
python scripts/task1f_handwritten.py data/handwritten/digits.jpg   # 1F: your own photo of the digits 1-9 then 0
python scripts/task2_examine.py           # 2: print the model and plot the conv1 filters and their effects
python scripts/task3_transformer.py       # 3: train the Vision Transformer
python scripts/task4_experiment.py 50-10-10   # 4: run the sweep (or 30-10-30); add --plot-only to redraw
python -m pytest                          # tests
```

**Task 5** needs the seattle-aquarium-pier data from Canvas, unzipped to `data/marinesitu/`:

```sh
uv sync --group yolo
python scripts/task5_yolo/compare_splits.py        # compare split methods (counts only, no image copying)
python scripts/task5_yolo/coco2yolo-v2.py data/marinesitu/output.json --method coverage --divisions 4 \
    --seed 34 --out data/marinesitu/yolo_dataset_cov4_s34
python scripts/task5_yolo/train_yolo.py data/marinesitu/yolo_dataset_cov4_s34/data.yaml --model yolo11n.pt \
    --imgsz 960 --epochs 20 --close-mosaic 10 --batch 8 --workers 1 --project outputs/runs/yolo
```

On Windows, keep `--workers` low. Each data-loader worker loads its own copy of PyTorch's CUDA libraries, and 4 workers ran out of virtual memory.

## Acknowledgements

- **Tutorials:** the PyTorch "Learn the Basics" tutorial and Gregor Koehler's MNIST tutorial on nextjournal.
- **Course materials:** the NetTransformer template (Bruce A. Maxwell and Andy Zhao); `coco2yolo-v2.py`, `category_statistics.py` and `train_yolo.py` (Bruce A. Maxwell). I fixed a Windows path bug in `category_statistics.py`.
- **Data:** MNIST, Fashion MNIST, and the Marine Situ seattle-aquarium-pier dataset.
- **AI assistance:** **Claude** (Anthropic's AI assistant, used through Claude Code) acted as a tutor and pair programmer. The report's acknowledgements section lists exactly which parts Claude wrote and which I typed.
