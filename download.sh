#!/usr/bin/env bash
set -euo pipefail

TSBAD=https://raw.githubusercontent.com/TheDatumOrg/TSB-AD/e0975a5f7d3e65ab77e9fab24d1b5b51acda8f48
OMNI=https://raw.githubusercontent.com/NetManAIOps/OmniAnomaly/7fb0e0acf89ea49908896bcc9f9e80fcfff6baf4/ServerMachineDataset

mkdir -p data/SMD/interpretation_label data/SMD/test_label
curl -fL -o data/TSB-AD-M.zip https://www.thedatum.org/datasets/TSB-AD-M.zip
unzip -q -o data/TSB-AD-M.zip -d data
curl -fL -o data/TSB-AD-M-Eva.csv "$TSBAD/Datasets/File_List/TSB-AD-M-Eva.csv"
for m in 1-{1..8} 2-{1..9} 3-{1..11}; do
  for d in interpretation_label test_label; do
    curl -fsL -o "data/SMD/$d/machine-$m.txt" "$OMNI/$d/machine-$m.txt"
  done
done
