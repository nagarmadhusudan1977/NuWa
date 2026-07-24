# NuWa Setup & Reproduction Walkthrough

This guide provides step-by-step instructions to clone, set up, and run the NuWa class-specific Vision Transformer (ViT) pruning codebase on a new system (Windows, Linux, or macOS) without encountering errors.

---

## 📋 Prerequisites

Before you begin, ensure the new system has the following installed:
1. **Git**: [Download Git](https://git-scm.com/)
2. **Python (3.9 - 3.11)**: Python 3.10 is highly recommended. [Download Python](https://www.python.org/downloads/)
3. **CUDA Toolkit (Optional)**: If you plan to run experiments on a GPU (NVIDIA), make sure CUDA is installed and configured (e.g., CUDA 11.8 or 12.1).

---

## 🚀 Step-by-Step Setup

### Step 1: Clone the Repository
Clone the repository from GitHub to the new system and navigate into the project directory:

```bash
git clone https://github.com/nagarmadhusudan1977/NuWa.git
cd NuWa
```

---

### Step 2: Set Up a Virtual Environment
It is highly recommended to use a clean virtual environment to avoid package conflicts.

#### On Windows:
```powershell
python -m venv .venv
.venv\Scripts\activate
```

#### On Linux / macOS:
```bash
python3 -m venv .venv
source .venv/bin/activate
```

---

### Step 3: Install PyTorch (with GPU support if available)
If you have an NVIDIA GPU, install the CUDA-enabled version of PyTorch first to ensure GPU acceleration is configured correctly.

*   **For CUDA 11.8**:
    ```bash
    pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
    ```
*   **For CUDA 12.1**:
    ```bash
    pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
    ```
*   **CPU Only (No GPU)**:
    You can skip this step and let the next command install the default CPU version.

---

### Step 4: Install Project Dependencies
Install the package in editable mode along with development dependencies:

```bash
pip install -e ".[dev]"
```

Additionally, if you want to use the web dashboard, install the dashboard requirements:
```bash
pip install -r requirements_dashboard.txt
```

---

### Step 5: Run Automated Tests to Verify Installation
Run `pytest` to make sure all modules, configs, and mocks are working correctly:

```bash
pytest
```
*Expected output: All unit tests (69+) should pass successfully.*

---

### Step 6: Configure the ImageNet Dataset Path
NuWa expects the standard ImageNet (ILSVRC2012) dataset layout:
```
<dataset_root>/
  ├── train/
  │     ├── n01440764/ (class folders)
  │     └── ...
  └── val/
        ├── n01440764/
        └── ...
```

To tell the codebase where the dataset is located, set the `NUWA_DATASET_ROOT` environment variable.

#### On Windows (PowerShell):
```powershell
$env:NUWA_DATASET_ROOT="C:\path\to\your\ImageNet"
```
*(To make it permanent on Windows, run `setx NUWA_DATASET_ROOT "C:\path\to\your\ImageNet"` in cmd, then restart your terminal).*

#### On Linux / macOS (Bash):
```bash
export NUWA_DATASET_ROOT="/path/to/your/ImageNet"
```

> [!NOTE]
> If `NUWA_DATASET_ROOT` is not configured, the codebase will automatically generate a mock synthetic dataset so you can still test execution without loading the full 150GB ImageNet dataset.

---

## 🏃 Running Experiments

### 1. Run a Fast Smoke Test (CPU-friendly)
Before running a heavy training loop, run a smoke test to verify the execution flow:
```bash
python scripts/run_experiment.py --config configs/experiments/smoke_test.yaml
```
This runs a rapid trial on a tiny model (`deit_tiny`) using only CPU and a few calibration samples.

### 2. Run a Real Experiment on ImageNet (GPU Recommended)
To run the full class-specific training and pruning process for a sub-task:
```bash
python scripts/run_experiment.py --config configs/experiments/deit_base_imagenet_s1.yaml
```
*   This will download the pretrained `deit_base_patch16_224` weights automatically via `timm`.
*   It performs **SKP** (10,000-step mask optimization), **Head Focus**, and **OFP** (least-squares feature pruning).
*   Output artifacts (logs, resolved config, metrics) are saved to `runs/deit_base_imagenet_s1/<timestamp>/`.

---

## 📊 Launching the Web Dashboard
You can visualize logs and experiment metrics through the interactive Streamlit dashboard.

Run the dashboard with:
```bash
streamlit run dashboard/app.py
```
This will start a local server, usually accessible at `http://localhost:8501` in your browser.
