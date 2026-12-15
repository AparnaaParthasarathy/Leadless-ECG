#!/usr/bin/env bash

set -e

# Train Random Forest for all lead configurations
for leads in 12 6 3 2 1; do
    echo "Running Random Forest with $leads leads..."
    python train_rf.py --leads "$leads"
done

echo "All Random Forest experiments completed!"