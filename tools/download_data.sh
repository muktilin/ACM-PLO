#!/usr/bin/env bash
set -euo pipefail

# Download MIT-States, UT-Zappos, C-GQA splits & GloVe embeddings into ./data
DATA_ROOT="${1:-data}"
mkdir -p "${DATA_ROOT}"
cd "${DATA_ROOT}"

# MIT-States
wget -c http://wednesday.csail.mit.edu/joseph_result/state_and_transformation/release_dataset.zip -O mit-states.zip
unzip -q mit-states.zip -d mit-states
mv mit-states/release_dataset/images mit-states/images
rm -rf mit-states/release_dataset mit-states.zip

# UT-Zappos
wget -c http://vision.cs.utexas.edu/projects/finegrained/utzap50k/ut-zap50k-images.zip -O ut-zappos.zip
unzip -q ut-zappos.zip -d ut-zappos/_images
rm -f ut-zappos.zip

# Splits (CZSL standard compositional-split-natural)
wget -c https://www.senthilpurushwalkam.com/publication/compositional/compositional_splits.tar.gz
tar -xzf compositional_splits.tar.gz
rm -f compositional_splits.tar.gz

echo "Datasets downloaded to ${DATA_ROOT}. Run: python tools/reorganize_utzap.py --data_root ${DATA_ROOT}/ut-zappos"
