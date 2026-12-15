# Leadless ECG

ECG classification project using the PTB-XL dataset (100 Hz records),
comparing SVM, Random Forest and CNN models.

## Setup
```bash
git clone https://github.com/AparnaaParthasarathy/Leadless-ECG.git
cd Leadless-ECG
pip install -r requirements.txt
```

(Optional) To keep the libraries separate from other projects, create a virtual environment before installing:
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Dataset
The data is not stored in this repo because it is too large (~2 GB).

Download `data.zip` from Google Drive:
https://drive.google.com/file/d/18bHiWZusJHllDTwESk7e4JMqvWatlMUb/view?usp=drive_link

Unzip it inside the project folder so you have:
```
Leadless-ECG/
└── data/
    ├── processed/      # NumPy arrays (X_train, X_val, X_test, y_*)
    ├── records100/     # raw PTB-XL ECG records
    └── *.csv           # metadata and train/val/test splits
```

## Pipeline
| Script | Purpose |
|---|---|
| `downloads_ecgs.py` | Download ECG records from PhysioNet |
| `filter_labels.py` | Filter diagnostic labels |
| `validate_ecgs.py` | Check downloaded records |
| `split_data.py` | Create train/val/test splits |
| `prepare_arrays.py` | Convert records to NumPy arrays |
| `normalize_ecgs.py` | Normalize the arrays |
| `verify_processed.py` | Verify processed data |
| `preprocessing.py` | Signal preprocessing helpers |
| `lead_config.py` | Lead selection settings |
| `test_ecg.py` | Quick test on a single ECG record |


## SVM Experiments

### Feature Extraction

Generate statistical, temporal, and frequency-domain
features from the preprocessed ECG recordings.

```bash
python feature_extraction.py
```

### Train All SVM Configurations

Train SVM classifiers using 12, 6, 3, 2, and 1 ECG leads.

```bash
bash run_svm.sh
```

To train an individual configuration:

```bash
python train_svm.py --leads 12
```

### Experimental Methodology

- Linear and RBF kernels
- Four-fold patient-separated cross-validation
- GridSearchCV for hyperparameter tuning
- StandardScaler within the training pipeline
- Balanced class weights
- Macro-F1 for model selection
- Held-out validation dataset for performance comparison

### Results

Results are automatically saved under:

`results/SVM/<n_leads>_leads/`

Each experiment saves:

- Trained model
- Cross-validation results
- Best hyperparameters
- Training time
- Evaluation metrics
- Classification report
- Individual predictions
- Confusion matrix
