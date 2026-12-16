
# LeadLess ECG — Studying ECG Classification Using Fewer Leads

CS6140 Machine Learning — Final Project
Northeastern University

## Project Overview

This project investigates whether ECG classification performance
can be maintained while reducing the number of ECG leads.

We compare three machine learning classifiers:

- Support Vector Machine (SVM)
- Random Forest (RF)
- One-Dimensional Convolutional Neural Network (1D CNN)

Each classifier is independently tuned, trained and evaluated
using 12, 6, 3, 2 and 1 ECG leads, resulting in 15 experimental
configurations.

## Dataset

We use the PTB-XL v1.0.3 dataset from PhysioNet:

https://physionet.org/content/ptb-xl/1.0.3/

The experiments use 100 Hz ECG recordings containing 1,000
samples per lead, corresponding to 10 seconds of ECG data.

Three mutually exclusive diagnostic superclasses are selected:

- NORM: Normal ECG
- MI: Myocardial Infarction
- STTC: ST/T Change

Recordings with ambiguous or overlapping diagnostic superclasses
are excluded.

### Dataset Distribution

| Split | Recordings | Patients | NORM | MI | STTC |
|---|---:|---:|---:|---:|---:|
| Training | 11,189 | 10,095 | 7,243 | 2,043 | 1,903 |
| Validation | 1,402 | 1,294 | 914 | 233 | 255 |
| Test | 1,410 | 1,267 | 912 | 256 | 242 |
| Total | 14,001 | 12,656 | 9,069 | 2,532 | 2,400 |

The official PTB-XL stratification folds are used:

- Folds 1–8: Training
- Fold 9: Validation
- Fold 10: Independent testing

Patient overlap between partitions is explicitly checked.

## Lead Configurations

| Number of Leads | Selected Leads |
|---|---|
| 12 | I, II, III, aVR, aVL, aVF, V1–V6 |
| 6 | I, II, aVF, V1, V2, V5 |
| 3 | II, V2, V5 |
| 2 | II, V2 |
| 1 | II |

The same predefined nested lead configurations are used
for all three classifiers.

## Installation

Clone the repository:

```bash
git clone https://github.com/AparnaaParthasarathy/Leadless-ECG.git
cd Leadless-ECG
```

Create and activate a virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Install dependencies:

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Install PyTorch if it is not already installed:

```bash
python -m pip install torch
```

The project supports CPU, CUDA and Apple Silicon MPS
for CNN training and inference.

## Dataset Setup

The dataset is not included in the GitHub repository
because of its size (approximately 2 GB).

Download the prepared data.zip archive:

https://drive.google.com/file/d/18bHiWZusJHllDTwESk7e4JMqvWatlMUb/view?usp=drive_link

Extract the archive inside the project directory.

The resulting directory structure should include:

```text
Leadless-ECG/
└── data/
    ├── processed/
    ├── records100/
    └── *.csv
```

Verify the prepared dataset:

```bash
python verify_processed.py
```

This checks array dimensions, label alignment, class
distributions, normalization and patient separation.

## Data Preprocessing Pipeline

| Script | Purpose |
|---|---|
| preprocessing.py | Initial dataset and metadata preparation |
| filter_labels.py | Select exclusive diagnostic superclasses |
| split_data.py | Create patient-separated partitions |
| downloads_ecgs.py | Download ECG waveform records |
| validate_ecgs.py | Validate waveform dimensions and integrity |
| prepare_arrays.py | Convert ECG records to NumPy arrays |
| normalize_ecgs.py | Normalize ECG waveforms |
| verify_processed.py | Verify processed datasets |
| lead_config.py | Define lead configurations |
| test_ecg.py | Test loading an individual ECG record |

Normalization statistics are computed from training
data only and applied to validation and test data.

During CNN cross-validation, normalization statistics
are computed separately from each fold's training partition.

## Feature Extraction

SVM and Random Forest use 20 handcrafted features per lead,
including statistical, temporal and frequency-domain features.

Features include:

- Mean, standard deviation, minimum and maximum
- Median, range and root mean square
- Skewness and kurtosis
- Quartiles and interquartile range
- First-difference statistics
- Zero-crossing rate
- Welch power spectral density band powers

Generate features:

```bash
python feature_extraction.py
```

The resulting feature dimensions are:

| Leads | Features |
|---:|---:|
| 12 | 240 |
| 6 | 120 |
| 3 | 60 |
| 2 | 40 |
| 1 | 20 |

CNN models use normalized ECG waveforms directly
instead of handcrafted features.

## Cross-Validation and Model Selection

Four-fold patient-separated cross-validation is performed
within the training partition using the official PTB-XL folds.

Macro-F1 is used for hyperparameter selection.

All three classifiers are tuned independently for each
of the five lead configurations.

The held-out validation set is used to compare lead
configurations and determine the minimum qualifying lead count.

The independent test set is used for final evaluation
after model configurations and selection criteria are fixed.

## SVM Experiments

Train all five SVM configurations:

```bash
bash run_svm.sh
```

Train an individual configuration:

```bash
python train_svm.py --leads 12
```

### Hyperparameter Search

- Kernel: Linear and RBF
- C: 0.1, 1, 10
- RBF gamma: scale, 0.01, 0.1
- Class weighting: Balanced

StandardScaler is fitted within the training pipeline
to prevent cross-validation leakage.

Each lead configuration evaluates 12 hyperparameter
combinations using four-fold cross-validation.

Results are stored in:

```text
results/SVM/
```

## Random Forest Experiments

Train all five Random Forest configurations:

```bash
bash run_rf.sh
```

Train an individual configuration:

```bash
python train_rf.py --leads 12
```

### Hyperparameter Search

- Number of trees: 100, 200
- Maximum depth: 10, 20, None
- Minimum samples per leaf: 1, 5
- Class weighting: Balanced

Each lead configuration evaluates 12 hyperparameter
combinations using four-fold cross-validation.

Results are stored in:

```text
results/RF/
```

## CNN Experiments

The CNN architecture consists of:

- Three one-dimensional convolutional blocks
- Batch normalization
- ReLU activation
- Max pooling
- Adaptive average pooling
- Fully connected classification layers
- Dropout regularization
- Three output logits

### Hyperparameter Search

- Learning rate: 0.001, 0.0003
- Dropout: 0.3, 0.5
- Batch size: 64
- Optimizer: AdamW
- Weight decay: 0.0001
- Maximum CV epochs: 30
- Early stopping patience: 5
- Loss: Class-weighted cross-entropy

Four hyperparameter combinations are evaluated
using four-fold cross-validation for each lead count.

The final training epoch count is determined from
the median best epoch across the selected configuration's
cross-validation folds, rounded to an integer.

### Tune and Train CNN Models

Tune an individual configuration:

```bash
python train_cnn.py --tune --leads 12
```

Train the final model using its selected hyperparameters:

```bash
python train_cnn.py --leads 12
```

To reproduce all five CNN experiments:

```bash
for leads in 12 6 3 2 1; do
    python train_cnn.py --tune --leads "$leads"
    python train_cnn.py --leads "$leads"
done
```

Completed tuning folds are saved to support resuming
interrupted hyperparameter searches.

Results are stored in:

```text
results/CNN/
```

## Evaluation Metrics

All classifiers use a shared evaluation pipeline
implemented in evaluation.py.

The following metrics are recorded:

- Accuracy
- Macro precision
- Macro recall
- Macro-F1
- Weighted F1
- Per-class recall
- Per-class F1
- Confusion matrices

Macro-F1 is the primary metric because the dataset
contains unequal class distributions.

## Success Criteria

A reduced-lead configuration qualifies only if all
three conditions are satisfied relative to its own
classifier's 12-lead baseline:

1. Macro-F1 retention is at least 95%.
2. MI recall decreases by no more than 5 percentage points.
3. STTC recall decreases by no more than 5 percentage points.

The minimum qualifying lead count is selected using
the validation dataset before independent test evaluation.

## Validation Analysis

After training all classifiers, run:

```bash
python analyze_results.py --models SVM RF CNN --split val
```

Results are saved to:

```text
results/summary/val_comparison.csv
```

## Independent Test Evaluation

Evaluate trained SVM and Random Forest models:

```bash
python evaluate_test.py --models SVM RF
```

Evaluate all five trained CNN models:

```bash
python evaluate_cnn_test.py
```

These scripts load trained models and perform inference
without retraining.

Generate the combined test analysis:

```bash
python analyze_results.py --models SVM RF CNN --split test
```

Results are saved to:

```text
results/summary/test_comparison.csv
```

## Experimental Results

### Validation Macro-F1 (%)

| Leads | SVM | Random Forest | CNN |
|---:|---:|---:|---:|
| 12 | 65.22 | 64.96 | 73.55 |
| 6 | 64.13 | 62.62 | 73.46 |
| 3 | 62.87 | 62.22 | 70.64 |
| 2 | 59.21 | 57.10 | 69.72 |
| 1 | 54.33 | 53.20 | 63.82 |

### Test Macro-F1 (%)

| Leads | SVM | Random Forest | CNN |
|---:|---:|---:|---:|
| 12 | 62.87 | 63.90 | 75.28 |
| 6 | 62.66 | 61.86 | 71.75 |
| 3 | 62.66 | 60.63 | 72.37 |
| 2 | 58.80 | 59.19 | 70.01 |
| 1 | 54.38 | 53.93 | 65.14 |

### Test Macro-F1 Retention (%)

| Leads | SVM | Random Forest | CNN |
|---:|---:|---:|---:|
| 12 | 100.00 | 100.00 | 100.00 |
| 6 | 99.66 | 96.81 | 95.31 |
| 3 | 99.67 | 94.88 | 96.13 |
| 2 | 93.53 | 92.62 | 93.00 |
| 1 | 86.49 | 84.39 | 86.53 |

### Minimum Qualifying Lead Counts

| Classifier | Validation | Test |
|---|---:|---:|
| SVM | 3 | 3 |
| Random Forest | 3 | 6 |
| CNN | 12 | 12 |

The test column reports retrospective qualification
across the predefined experimental configurations,
not a new model selection decision.

### Key Findings

- SVM achieves a 75% lead reduction while retaining
  99.67% of its baseline test Macro-F1 and satisfying
  both disease-specific recall constraints.

- The validation-selected three-lead Random Forest
  narrowly fails the test Macro-F1 retention threshold.
  Its six-lead configuration satisfies all test criteria.

- CNN achieves the highest absolute Macro-F1 across
  every tested lead configuration.

- The single-lead CNN outperforms both 12-lead
  classical classifiers in test Macro-F1.

- The three-lead CNN retains 96.13% of its baseline
  test Macro-F1 but fails the STTC recall constraint.

- No reduced-lead CNN configuration satisfies all
  three predefined success criteria.

These findings demonstrate the distinction between
absolute classification performance and performance
retention relative to a classifier-specific baseline.

## Visualization

Generate the CNN-specific figures:

```bash
python plot_cnn_results.py
```

Generate the combined comparison figures:

```bash
python plot_results.py --models SVM RF CNN
```

The project generates:

- 17 combined comparison figures
- 19 CNN-specific figures
- PNG and PDF versions of every figure

Figures include:

- Validation and test Macro-F1
- Classification accuracy
- Per-class recall
- Macro-F1 retention
- Disease-specific recall changes
- Success criteria comparisons
- CNN training and validation loss curves
- CNN validation Macro-F1 learning curves
- Hyperparameter tuning comparisons
- CNN cross-validation performance
- Model complexity
- Recorded tuning and training times

Combined figures:

```text
results/figures/
```

CNN-specific figures:

```text
results/figures/CNN/
```

### Selected Results

![Test Macro-F1](results/figures/test_macro_f1.png)

![Test Macro-F1 Retention](results/figures/test_f1_retention.png)

![Success Criteria](results/figures/test_success_criteria.png)

## Saved Experimental Outputs

Each model configuration contains:

- Cross-validation results
- Selected hyperparameters
- Training information
- Validation metrics
- Test metrics
- Classification reports
- Individual predictions
- Confusion matrices

CNN configurations additionally contain:

- Saved PyTorch checkpoints
- Cross-validation learning histories
- Final training histories
- Selected epoch counts
- Trainable parameter counts

SVM and Random Forest model binaries are generated
locally and excluded from GitHub because of their size.

CNN checkpoints and experimental results are included
in the repository.

## Reproducibility

To reproduce the complete experiment using the
prepared dataset:

```bash
python verify_processed.py

python feature_extraction.py

bash run_svm.sh
bash run_rf.sh

for leads in 12 6 3 2 1; do
    python train_cnn.py --tune --leads "$leads"
    python train_cnn.py --leads "$leads"
done

python analyze_results.py --models SVM RF CNN --split val

python evaluate_test.py --models SVM RF
python evaluate_cnn_test.py

python analyze_results.py --models SVM RF CNN --split test

python plot_cnn_results.py
python plot_results.py --models SVM RF CNN
```

A random seed of 42 is used throughout the model
training experiments.

Exact numerical reproducibility may vary across
hardware, operating systems, library versions and
PyTorch computational backends.

## Limitations

- Only three mutually exclusive diagnostic
  superclasses are considered.
- The dataset is class-imbalanced.
- Only predefined nested lead configurations are
  investigated, rather than every possible combination.
- Classical classifiers rely on handcrafted features.
- Absolute disease-specific recall remains limited
  for several configurations.
- Cross-validation scores are used for tuning and
  should not be interpreted as independent test estimates.
- Experiments were conducted on different hardware.
- Recorded timing comparisons include tuning and
  final training but may differ in measurement overhead.
- External clinical validation has not been performed.

This project is intended for academic research and
is not a clinically validated diagnostic system.

## Dataset References

Wagner, P., et al. (2020).
PTB-XL, a large publicly available electrocardiography dataset.
Scientific Data, 7, 154.
https://doi.org/10.1038/s41597-020-0495-6

PTB-XL v1.0.3, PhysioNet.
https://physionet.org/content/ptb-xl/1.0.3/

## Contributors

- Sajia Sayed
- Aparnaa Parthasarathy

CS6140 Machine Learning
Northeastern University
