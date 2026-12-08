# Start here

## How we'll work

You write all the project code and run every command yourself. I provide:

- **Guide pages** in `guide/`, one per milestone. Each page explains a concept right before the exercise that uses it.
- **Automatic checks** in `checks/`. These are tests that run your functions on small practice videos. They tell you exactly what's wrong. You never edit these files.
- **Reviews.** When a check passes, ask me something like "review exercise 1.2" and I'll read your code. Passing checks doesn't mean the code is good. I'll point out what works, what's fragile and what a reviewer would ask about.

The loop for every exercise:

1. Read the concept section.
2. Write the function.
3. Run its check, for example `python -m pytest checks -v -k ex1_2`.
4. If the check fails, read the message. It says what was expected and what your code returned.
5. When it passes, ask me for a review, then commit.

If you get stuck, open the hints one at a time; each reveals a little more. Or ask me, and tell me what you tried and what error you saw. One rule: don't keep code you can't explain. At the end of each milestone you answer a few check questions to me in your own words.

## The question this project answers

> When a detector flags a video made with a method it has never seen, does its heatmap point to the part of the face that was actually edited?

That gives two separate measurements:

1. **Detection:** Is the video fake? This is measured with AUROC and with how often genuine clips get falsely flagged.
2. **Explanation:** Does the hottest point of the heatmap fall inside the region that was really edited? This is measured with a hit rate, compared against a simple guess that always picks the centre of the face.

A detector can get the first right while failing the second. That gap is what makes this project interesting.

## Roadmap

| # | Milestone | What you learn | Where it runs |
|---|---|---|---|
| 0 | Setup and data request | virtual environments, packages, git | laptop |
| 1 | Line up the real clip, the fake clip and the edit mask | NumPy arrays, reading video with OpenCV, masks | laptop |
| 2 | Face crops, frame sampling and keeping clip groups in one split | face detection, bounding boxes, data leakage | laptop |
| 3 | First detector: fine-tuning a pretrained ResNet-18 | CNNs, transfer learning, the training loop | Kaggle GPU |
| 4 | Evaluation | confusion matrix, AUROC, choosing a threshold on validation data, false-alarm rate | laptop |
| 5 | Grad-CAM heatmaps and the hit-rate test | explainable AI, comparing against a baseline | laptop |
| 6 | Unseen methods and compression | leave-one-method-out testing, data augmentation, a newer test set (DF40) | Kaggle GPU |
| 7 | Demo app | uploads, score timeline, heatmaps, responsible design choices | laptop |
| 8 | Audio extension | spectrograms, FakeAVCeleb | Kaggle GPU |

Your laptop has an i5-1335U, 16 GB of RAM and no NVIDIA GPU. That's enough for milestones 1, 2, 4, 5 and 7. Training (milestones 3, 6 and 8) would take hours per run on it, so we'll train in a Kaggle notebook, which has a free GPU. I'll explain the setup when you reach milestone 3.

---

## Step 0: Setup

Do all of this yourself. Run the commands in the VS Code terminal (**Terminal > New Terminal**).

### 0.1 Request FaceForensics++ access (do this today)

Go to https://github.com/ondyari/FaceForensics and follow the dataset access instructions. You fill in a short Google form and agree to the terms of use. They then email you a download script. Approval can take several days, so request it now. Milestone 1 doesn't wait for it, because you start on practice clips.

When the data arrives, store it **outside OneDrive**, for example in `C:\deepfake-data\ffpp`. The videos take several gigabytes, and OneDrive would try to upload all of them. The terms of use also don't allow sharing the data, so it must never go into git or onto GitHub.

FakeAVCeleb, needed in milestone 8, also has a request form. You can request it now or later.

### 0.2 Open the project folder

In VS Code, use **File > Open Folder** and choose `Desktop\explainable-deepfake-detection`. You'll see two folders I made, `guide/` and `checks/`. Everything else, you create.

### 0.3 Create a virtual environment

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

A virtual environment is a private set of Python packages for this project. Installing PyTorch here later won't change your other projects. Once it's active, your terminal prompt starts with `(.venv)`. Activate it every time you open a new terminal.

If PowerShell says running scripts is disabled, run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once, then activate again.

Then press **Ctrl+Shift+P**, choose **Python: Select Interpreter** and pick the one inside `.venv`. VS Code then knows which packages you have.

### 0.4 Make your code importable

Create an empty file at `src/deepfake_xai/__init__.py`. That file is what makes the folder a Python **package** named `deepfake_xai`.

Create `pyproject.toml` in the project root:

```toml
[build-system]
requires = ["setuptools>=68"]
build-backend = "setuptools.build_meta"

[project]
name = "deepfake-xai"
version = "0.1.0"
requires-python = ">=3.10"
dependencies = ["numpy", "opencv-python", "matplotlib"]

[tool.setuptools.packages.find]
where = ["src"]
```

The parts of this file:

- `[build-system]` tells pip which tool installs the project.
- `[project]` holds your project's name and the packages it needs.
- `[tool.setuptools...]` says your code lives in `src/`.

Then install the project and the testing tool:

```powershell
python -m pip install -e . pytest
```

The `-e` stands for **editable**. Python imports your code straight from `src/`, so your edits take effect without reinstalling. It also means `import deepfake_xai` works from scripts, checks and notebooks alike.

Check that it worked:

```powershell
python -c "import cv2, numpy, matplotlib, deepfake_xai; print('ready, OpenCV', cv2.__version__)"
```

### 0.5 Set up git

Create a file named `.gitignore` in the project root. It lists what git should never save:

```
.venv/
data/
outputs/
__pycache__/
.pytest_cache/
*.egg-info/
```

Here's why each one is excluded:

- `.venv/` contains thousands of files that anyone can recreate with one install command.
- `data/` holds videos, which are large, and the dataset terms forbid sharing them.
- `outputs/` holds figures your scripts can regenerate.
- The last three are temporary files that Python, pytest and pip create.

Then save your first commit:

```powershell
git init
git add .
git commit -m "Project setup"
```

### 0.6 Run the checks for the first time

```powershell
python -m pytest checks -q
```

You should see **22 failed**. That's expected. Each failure names the file or function to create, so this list is your to-do list for milestone 1.

When you get here, tell me and move on to [01_data_alignment.md](01_data_alignment.md).
