# LeadLess ECG - Studying ECG Classification Using Fewer Leads

CS6140 Machine Learning: Final Project  
Northeastern University

## 1. Project Overview

This project investigates how reducing the number of ECG leads affects classification performance. We compare three machine learning models:

- Support Vector Machine (SVM)
- Random Forest (RF)
- One-Dimensional Convolutional Neural Network (1D CNN)

Each model is independently tuned, trained and evaluated using 12, 6, 3, 2 and 1 ECG leads, resulting in 15 experimental configurations.

## 2. Dataset

We use the [PTB-XL v1.0.3 dataset](https://physionet.org/content/ptb-xl/1.0.3/), containing 10-second ECG recordings sampled at 100 Hz.

After filtering overlapping diagnostic labels, 14,001 recordings belonging to three classes were selected:

- NORM: Normal ECG
- MI: Myocardial Infarction
- STTC: ST/T Changes

| Dataset | Recordings |
|---|---:|
| Training | 11,189 |
| Validation | 1,402 |
| Test | 1,410 |
| Total | 14,001 |

The official PTB-XL folds are used to ensure patient-separated training, validation and test sets.

### Lead Configurations

| Number of leads | Selected leads |
|---|---|
| 12 | All 12 leads |
| 6 | I, II, aVF, V1, V2, V5 |
| 3 | II, V2, V5 |
| 2 | II, V2 |
| 1 | II |

## 3. Installation

### Step 1: Clone the repository

```bash
git clone https://github.com/AparnaaParthasarathy/Leadless-ECG.git
cd Leadless-ECG
```

### Step 2: Create and activate a virtual environment

```bash
python3 -m venv .venv
source .venv/bin/activate
```

The commands in this README are intended for macOS, Linux or a compatible Bash environment.

### Step 3: Install dependencies

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

If PyTorch is not already installed:

```bash
python -m pip install torch
```

CNN training supports CPU, CUDA and Apple Silicon MPS.

## 4. Dataset Setup

The dataset is not included in GitHub due to its size
(approximately 2 GB).

[Download the prepared dataset (data.zip)](https://drive.google.com/file/d/18bHiWZusJHllDTwESk7e4JMqvWatlMUb/view?usp=drive_link)

### Repository Structure

After cloning the repository:

```text
Leadless-ECG/
├── results/
├── requirements.txt
├── README.md
└── Python and shell scripts
```

### Adding the Dataset

Download and extract `data.zip`. Place the extracted
`data/` folder inside the cloned `Leadless-ECG/` directory.

The dataset should be organized as follows:

```text
Leadless-ECG/
└── data/
    ├── processed/
    ├── records100/
    └── Metadata CSV files
```

Verify the dataset before training:

```bash
python verify_processed.py
```

The shared dataset is already preprocessed, so the
preprocessing steps do not need to be repeated.

## 5. Reproducing the Experiments

Run the following steps in order from the project directory with the virtual environment activated.

### Step 1: Extract features

SVM and Random Forest use 20 handcrafted features per lead. CNN uses normalized ECG waveforms directly.

```bash
python feature_extraction.py
```

### Step 2: Train SVM models

```bash
bash run_svm.sh
```

To train an individual lead configuration:

```bash
python train_svm.py --leads 12
```

### Step 3: Train Random Forest models

```bash
bash run_rf.sh
```

To train an individual lead configuration:

```bash
python train_rf.py --leads 12
```

### Step 4: Tune and train CNN models

```bash
for leads in 12 6 3 2 1; do
    python train_cnn.py --tune --leads "$leads"
    python train_cnn.py --leads "$leads"
done
```

Each model is tuned using four-fold patient-separated cross-validation, with macro-F1 used for hyperparameter selection.

CNN tuning can resume from previously completed folds. Preserve the original results before starting a fresh experiment.

Training time depends on the available hardware.

### Step 5: Generate validation results

```bash
python analyze_results.py --models SVM RF CNN --split val
```

### Step 6: Evaluate the independent test dataset

```bash
python evaluate_test.py --models SVM RF
python evaluate_cnn_test.py
```

Generate the combined test comparison:

```bash
python analyze_results.py --models SVM RF CNN --split test
```

### Step 7: Generate visualizations

```bash
python plot_cnn_results.py
python plot_results.py --models SVM RF CNN
```

## 6. Evaluation Criteria

A reduced-lead configuration is considered successful when it meets all three conditions relative to its own 12-lead baseline:

- Retains at least 95% of the baseline macro-F1 score.
- MI recall decreases by no more than 5 percentage points.
- STTC recall decreases by no more than 5 percentage points.

The minimum qualifying lead count is selected using validation results and assessed on the independent test dataset.

## 7. Experimental Results

### Test Macro-F1 (%)

| Leads | SVM | Random Forest | CNN |
|---:|---:|---:|---:|
| 12 | 62.87 | 63.90 | 75.28 |
| 6 | 62.66 | 61.86 | 71.75 |
| 3 | 62.66 | 60.63 | 72.37 |
| 2 | 58.80 | 59.19 | 70.01 |
| 1 | 54.38 | 53.93 | 65.14 |

### Key Findings

- The 12-lead CNN achieved the highest overall test macro-F1 of 75.28% and accuracy of 81.99%.
- The three-lead SVM retained 99.67% of its baseline macro-F1 and satisfied all three success criteria.
- The validation-selected three-lead Random Forest narrowly failed the test retention threshold.
- No reduced-lead CNN configuration met all three success criteria, despite CNN achieving the highest absolute macro-F1 at every lead count.

## 8. Saved Results

Experimental results are organized as follows:

| Directory | Contents |
|---|---|
| `results/SVM/` | SVM experimental results |
| `results/RF/` | Random Forest experimental results |
| `results/CNN/` | CNN results and saved checkpoints |
| `results/summary/` | Combined validation and test comparisons |
| `results/figures/` | Comparison graphs and CNN visualizations |

The repository includes evaluation metrics, predictions, classification reports, confusion matrices and hyperparameter tuning results.

SVM and Random Forest model binaries are excluded from GitHub because of their size. They are generated locally during training.

A fixed random seed of 42 is used throughout the experiments. Exact numerical results may vary slightly depending on hardware, software versions and computational backends.

## 9. Limitations

The study considers only three mutually exclusive diagnostic classes and five predefined lead configurations. External clinical validation has not been performed.

This project is intended for academic research and is not a clinically validated diagnostic system.

## 10. References

Wagner, P., et al. (2020). PTB-XL, a large publicly available electrocardiography dataset. Scientific Data, 7, 154.

https://doi.org/10.1038/s41597-020-0495-6

Dataset: https://physionet.org/content/ptb-xl/1.0.3/

## Contributors

- Sajia Sayed
- Aparnaa Parthasarathy

CS6140 Machine Learning  
Northeastern University