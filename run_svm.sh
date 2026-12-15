#!/usr/bin/env bash

# Stop if any experiment fails
set -e

# Train SVM for all five ECG lead configurations
for leads in 12 6 3 2 1; do
    echo "Running SVM with $leads leads..."
    python train_svm.py --leads "$leads"
done

echo "All SVM experiments completed!"