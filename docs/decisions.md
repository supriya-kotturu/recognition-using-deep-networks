# Decision Log

## D-01: Project layout

**Options**
1. **Flat:** one `.py` per task at the repo root; Task 1E imports `MyNetwork` from `train_mnist.py`.
2. **src package + task scripts:** shared code (models, data, train/eval loops) lives in `src/recognition/`; each task gets a thin script in `scripts/`.

**Trade-offs**
- Flat: what the assignment template literally shows, and Gradescope gets plain files. Downside: Task 1E, Task 2, Task 3 and Task 4 all import from one task's file, so shared code ends up in the wrong place and gets copy-pasted.
- src + scripts: one definition of each model and loop, testable with pytest, the standard layout for Python projects. Downside: needs `uv sync` (editable install) for the imports to work; the Gradescope upload has to keep the folder structure.

**Choice:** 2 (src package + task scripts). Each script still follows the graded structure (header, functions, `main(argv)`, `__main__` guard).
