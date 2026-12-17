# Robust Cross-Session Eye & Pupil Tracking for Head-Fixed Mice

CS-433 Machine Learning — Project 2 (ML4Science), in collaboration with the **Priestley Lab** (EPFL).

---

## Context

The Priestley Lab studies the hippocampus using a head-fixed behavioral setup: a mouse runs on a wheel while facing screens that present a virtual-reality environment, with a licking spout that dispenses sweet-water rewards. A two-photon (2p) microscope records hippocampal activity from above, and side cameras film every session, capturing the head and front of the mouse's body.

Alongside the neural data, the lab uses behavioral signals : running speed, licking rate, and **eye and pupil position/movement**. The eye and pupil are tracked with [DeepLabCut](https://www.mackenziemathislab.org/deeplabcut) (DLC), a markerless pose-estimation library, trained to detect **8 keypoints**:

- Eye: ventral, dorsal, posterior, anterior
- Pupil: ventral, dorsal, posterior, anterior

**The problem.** The trained model generalizes poorly to new recordings. As soon as the conditions shift — a different mouse, a slightly different camera angle (including a mirrored view of the other eye), a new session, or different lighting — predictions degrade badly: keypoints land far from the real positions, or are not detected at all (frames returned with no keypoints). The lab's current workaround is to label a handful of new frames and retrain the model for each new session, which does not scale.

**Our goal.** Produce a tracking pipeline that generalizes across mice, sessions, angles, and lighting conditions : trained once, usable afterward with no per-session retraining.

## Method

The full method — label correction, training setup, augmentations, backbone comparison, and evaluation (LOSO, Grad-CAM, eye-swap) — is documented in our report: [`report/ML4Science.pdf`](report/ML4Science.pdf). In short: a single HRNet-W32 DeepLabCut model trained with horizontal-flip and lighting augmentation on corrected labels, evaluated leave-one-session-out, with a final model retrained on all sessions for the lab.

## Repository structure

```
.
├── README.md
├── .github/
│   └── pull_request_template.md
├── data/              # raw & processed data — gitignored, never pushed
├── src/               # reusable code, importable as a package
├── results/           # figures and outputs
├── tutorial.ipynb     # walkthrough: train a demo model, visualize results, use the final model
└── requirements.txt   # pinned dependencies
```

## Setup

DeepLabCut and all other libraries are installed as **pinned dependencies in an isolated environment**; they are never copied into this repository.

```bash
conda create -n ml4science python=3.10
conda activate ml4science
pip install -r requirements.txt
```

Run the tests from the repository root with `python -m pytest`. The tests that touch DeepLabCut build a small synthetic project in a temporary folder, so they need no data and no GPU.

## Data

The data is provided by the Priestley Lab and is **not** included in this repository (`data/` is gitignored), as it is sensitive. To request access, contact **Adam Cohen (adam.cohen@epfl.ch)** or the Priestley Lab directly.
Once obtained, place the labelled sessions under `data/labeled-data/` — one folder per session, in DeepLabCut's native format.

## Running an experiment

For a guided walkthrough, open [`tutorial.ipynb`](tutorial.ipynb): it trains a tiny demo model on CPU in a few minutes, visualizes the saved results in `results/` with `src/viz.py`, and shows how to run the exported final model on new frames.

From the repo root, with the `ml4science` env active and the lab data in `data/labeled-data/`:

```
python run.py <name> <condition>                                   # full run: 4 folds, 100 epochs
python run.py <name>-test <condition> --epochs 5 --held-out 110535 # quick check first
```

- `<name>`: new for every run (an existing name is refused)
- `<condition>`: `no-aug`, `canonical`, `augmented`, `both`, `flip-only`, `light-only` or `soft-light` (defined in `src/experiments.py`, `CONDITIONS`)
- options: `--net <backbone>` (default `resnet_50`; also `resnet_101`, `hrnet_w18/w32/w48`, `cspnext_s/m/x`), `--lr X`, `--batch-size N`, `--seed N`, `--epochs N`, `--device cpu`, `--held-out <sessions>`

The backbone, learning rate, batch size and seed are saved with the results, so `load_results` / `compare` show them. `--seed` (default 42, DLC's) only changes the training randomness (weight init, batch order, augmentations), not the validation frames, so repeating a run with `--seed 1`, `--seed 2` shows how much a result varies between trainings.

Output: `results/<name>/<held_out>/metrics.json` (scores) and `predictions.h5` (for viz). Models go to `dlc/`.

Compare runs:

```
python -c "from src.experiments import load_results, compare; print(compare(load_results()))"
```

### Eye-swap test

Every fold is also scored with its eye swapped with a random patch of the same frame (transform `swap` in `src/robustness.py`), to see whether the model uses the eye or its surroundings. In `metrics.json`, under `robustness.swap`:

- `follows_eye_rate`: share of keypoints predicted closer to the moved eye than to where it was. Near 1: the model uses the eye. Near 0: it uses the context.
- `mean_error_px`: error against the moved eye; `context_error_px`: distance to where the eye was.
- `detection_rate`: drops if the model loses confidence without the eye's usual surroundings.

Folds trained before this test can be scored without retraining, with their trained model on disk (pass `config=` to point to the project's `config.yaml` if it was moved):

```
python -c "from src.experiments import add_transforms; add_transforms('baseline-v1', '110535')"
python -c "from src.experiments import load_results, compare; print(compare(load_results(), 'follows_eye_rate', 'swap'))"
```

`viz.show_swap` draws one swapped frame, with the model's predictions from `robustness.predict_transformed(config, shuffle, trainingsetindex, "swap")`.

### Grad-CAM

`src/gradcam.py` shows where a trained model looks: each keypoint's heatmap peak is back-propagated to the backbone's output, which gives a map over the frame (Grad-CAM). How much of that map falls inside the eye box (the box the swap test moves) is stored per fold in `attention.csv`, next to `metrics.json`. It needs the fold's trained model on disk (`config=` as above):

```
python -c "from src.experiments import add_attention; add_attention('baseline-v1', '115300')"
python -c "from src.experiments import load_attention, compare_attention; print(compare_attention(load_attention()))"
```

- `eye_share`: share of the attention inside the eye box, for each keypoint and for their mean (`bodypart` = `all`).
- `chance`: the box's share of the frame, which is what attention spread evenly would score. A model that uses the eye scores well above it.

To see the maps, load folds with `experiments.load_fold_model(name, held_out)`. Then use `viz.show_gradcam` for one frame (one keypoint, or all of them), `viz.compare_gradcam` for the same frame under several models side by side, and `viz.plot_attention` for the shares per experiment.

## Final model

Once the experiments picked a setup, the final model is trained the same way on every labelled session, with no held-out session (the usual validation frames still pick the snapshot):

```
python train_final.py final-aug-hrnet                 # augmented + hrnet_w32, 100 epochs
python train_final.py final-test --epochs 2           # quick check first
```

Options: a condition after the name (default `augmented`), `--net`, `--epochs`, `--lr`, `--batch-size`, `--device`.

The exported model (weights + config, one `.pt` file) is in `dlc/<name>-*/exported-models-pytorch/`; that file is what the lab needs. `results/<name>/final.json` records what it was trained with (condition, backbone, epochs, sessions, snapshot, exported file). Its expected error on new sessions is the one the LOSO folds measured for the same setup.

## Code style

We keep code readable through clear naming and type hints rather than heavy commenting. Inline comments are reserved for the non-obvious *why* — never to restate what the code already says.

Functions and classes are documented with concise docstrings:
- a one-line summary of what it does, in the imperative;
- an `Args:` / `Returns:` block only when the signature isn't self-explanatory.

Trivial helpers may rely on a descriptive name and type hints alone.

```python
def normalize_contrast(frame: np.ndarray, clip_limit: float = 2.0) -> np.ndarray:
    """Apply CLAHE contrast normalization to a grayscale frame."""
    ...
```

## Team process

Our team follows a consistent GitHub workflow so that the project history stays readable, every change is traceable to a reason, and `main` always remains in a working state. The process is as follows.

**1. Every change starts with an issue.**
Before any code is written, the change is described in a GitHub issue with a clear, specific title, a description of the motivation and intended outcome, and at least one label (e.g. `enhancement`, `preprocessing`, `model`, `documentation`). The title should read like an action — for example *"Add CLAHE contrast normalization to preprocessing"* — because it becomes the branch name. Issues are the backbone of the project: they serve both as our to-do list and as a record of why each change exists.

**2. Branches are created from their issue.**
We do not create branches by hand with arbitrary names. We open the issue and use GitHub's *"Create a branch"* link, which produces a branch already linked to the issue and named with the `<issue-number>-issue-title` convention (e.g. `18-add-clahe-contrast-normalization`). Because the branch is tied to its issue, any line of code can be traced back to the reason it exists — which is also why issue titles must be meaningful.

**Commit messages.**
Commits are written in the imperative mood and capture one logical change: *"Add CLAHE contrast normalization"*. The subject line is short (~50 characters), capitalized, with no trailing period. When the reason for a change isn't obvious from the subject, a short body explains the *why*. This keeps `git log` readable as a record of decisions rather than noise.

**3. Bug fixes may skip the issue, but not the naming.**
When a bug reaches the repository and needs a direct correction, a fixing branch can be created without opening an issue first. It must still follow the `fix/<short-description>` convention (e.g. `fix/flipped-eye-keypoint-order`). Everything below still applies.

**4. All work enters `main` through a Pull Request.**
When a branch is ready, we open a Pull Request that links its issue with a closing keyword (`Closes #18`), so that merging the PR closes the issue automatically. Every PR follows the repository's PR template and requires at least one reviewer's approval before it can be merged.

**5. Reviews are thorough and constructive.**
A review is never a rubber stamp. The reviewer checks out the branch and tests the claims made in the PR description, thanks the author and highlights what was done well, and requests changes where needed — on code quality and/or documentation. Approval is given only once the PR does what it claims and meets our standards.

**6. Merge and clean up.**
Once approved, the PR is merged into `main`, the linked issue closes automatically, and the branch is deleted (the repository is set to delete merged branches automatically). No stale branches are left behind.

**7. Personal branches.**
Each of the three team member has a `personal/<member_name>` branch in which they can test any code and method they want. These branches are never merged and can serve as exploratory process for future issues.

## Authors & supervision

- **Team:** Adam Cohen, Edouard Fousson, Sebastien Nyiri
- **Lab supervisor:** Daniel Molinuevo Gomez, Priestley Lab
- **Course:** CS-433 Machine Learning, EPFL — Fall 2026
