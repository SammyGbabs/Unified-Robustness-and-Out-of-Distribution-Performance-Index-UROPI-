# Unified-Robustness-and-Out-of-Distribution-Performance-Index-UROPI-
We're building UROPI - a robustness evaluation framework that exposes the tradeoffs current leaderboards hide. Rather than claiming a single "right" robustness score, we'll show empirically that model rankings flip across deployment priorities, and we'll validate our framework by predicting performance on held-out distribution shifts.

### Setup

### Prerequisites
- Conda ([install Miniconda](https://docs.conda.io/en/latest/miniconda.html))
  - Windows: download the `.exe` installer
  - Mac: download the `.pkg` installer
  - Linux: download the `.sh` installer

### Installation

```bash
# Clone the repo
git clone the repo
cd UROPI

# Create and activate the environment
conda env create -f environment.yml

# Activate
conda activate uropi
```

### Verify your setup

```bash
python scripts/hello_world.py

# Download CIFAR-10-C (optional)
# This will be downloaded automatically the first time you run the evaluation script.
python scripts/evaluate_cifar10c_loader.py --data-root ./data
```

### Running Tests

```bash
# Run the full test suite
pytest -q

# Run only the UROPI metric and attack tests
pytest tests/test_ece.py tests/test_mce.py tests/test_autoattack.py -q
```

### Data Downloads

CIFAR-10-C is downloaded automatically by the dataset loader on first use.
