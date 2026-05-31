# Apple Scab vs Cedar Apple Rust Classifier

Binary image classifier for distinguishing **Apple Scab** from **Cedar Apple Rust** in apple leaf images from the Kaggle PlantDisease dataset:

https://www.kaggle.com/datasets/emmarex/plantdisease

The project trains two ResNet18 variants:

- **Scratch**: ResNet18 initialized randomly.
- **Transfer**: ResNet18 initialized with ImageNet weights.

It then quantifies the accuracy gap and generates per-class ROC curves, confusion matrices, classification reports, training curves, and a comparison table.

## Project Structure

```text
.
+-- configs/
|   +-- resnet18_binary.yaml
+-- scripts/
|   +-- download_kaggle.py
+-- src/
|   +-- apple_leaf_classifier/
|       +-- app.py
|       +-- cli.py
|       +-- config.py
|       +-- data.py
|       +-- evaluate.py
|       +-- gradcam.py
|       +-- models.py
|       +-- predict.py
|       +-- train.py
|       +-- utils.py
+-- tests/
|   +-- test_core.py
+-- requirements.txt
+-- pyproject.toml
```

## Setup

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install -e .
```

For Kaggle download, place your API token at:

```text
C:\Users\<you>\.kaggle\kaggle.json
```

Then run:

```powershell
python scripts/download_kaggle.py --output data/raw
```

You can also download manually from Kaggle and extract the archive under `data/raw`.

## Expected Dataset Layout

The preparation script scans recursively, so either of these layouts works:

```text
data/raw/PlantVillage/Apple___Apple_scab/*.JPG
data/raw/PlantVillage/Apple___Cedar_apple_rust/*.JPG
```

or:

```text
data/raw/Apple___Apple_scab/*.JPG
data/raw/Apple___Cedar_apple_rust/*.JPG
```

## Prepare Two-Class Splits

```powershell
python -m apple_leaf_classifier.cli --config configs/resnet18_binary.yaml prepare
```

This creates deterministic train/validation/test splits at:

```text
data/processed/apple_scab_vs_cedar_rust/
```

## Train Both Experiments

```powershell
python -m apple_leaf_classifier.cli --config configs/resnet18_binary.yaml train-all
```

Outputs are written to:

```text
runs/apple_scab_vs_cedar_rust/
+-- scratch/
+-- imagenet/
```

Each run includes:

- `best_model.pt`
- `last_model.pt`
- `history.csv`
- `metrics.json`
- `test_metrics.json`
- `test_classification_report.csv`
- `test_confusion_matrix.png`
- `test_roc_curves.png`
- `test_roc_points.csv`
- `training_curves.png`
- `test_predictions.csv`

## Compare Accuracy Gap

```powershell
python -m apple_leaf_classifier.cli --config configs/resnet18_binary.yaml compare
```

This writes:

```text
runs/apple_scab_vs_cedar_rust/comparison.csv
runs/apple_scab_vs_cedar_rust/comparison.json
runs/apple_scab_vs_cedar_rust/accuracy_gap.png
```

## Predict One Image

```powershell
python -m apple_leaf_classifier.cli predict `
  --checkpoint runs/apple_scab_vs_cedar_rust/imagenet/best_model.pt `
  --image path\to\leaf.jpg
```

## Explain One Prediction With Grad-CAM

```powershell
python -m apple_leaf_classifier.cli explain `
  --checkpoint runs/apple_scab_vs_cedar_rust/imagenet/best_model.pt `
  --image path\to\leaf.jpg `
  --output runs/apple_scab_vs_cedar_rust/gradcam.png
```

## Optional Dashboard

```powershell
streamlit run src/apple_leaf_classifier/app.py
```

The dashboard reads generated metrics and plots from `runs/apple_scab_vs_cedar_rust`.

## Notes

- The transfer run downloads ImageNet weights through torchvision if they are not already cached.
- If network is unavailable, set `experiments.imagenet.enabled: false` in the config or train only the scratch experiment.
- For a quick smoke test, lower `training.epochs` to `1` and optionally set `debug.max_images_per_class`.
- Run `python -m pytest -q` after installing `requirements.txt` to execute the included smoke tests.
