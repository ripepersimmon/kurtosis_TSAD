# Adaptive Kurtosis-Weighted Channel Fusion

Code to reproduce the results of "Adaptive Kurtosis-Weighted Channel Fusion for Multivariate Time-Series Anomaly Detection".

`kfusion.py` implements the fusion rule (temporal pooling with W=100 and stride 10, channel weights
sqrt(max(kurtosis, 0)) + 0.05, overlap-averaging back to the time axis):

```python
from kfusion import fuse
score = fuse(E)  # E: (T, C) channel-wise anomaly evidence of a detector
```

## Setup

Python 3.11.

```bash
pip install -r requirements.txt
```

`requirements.txt` is the environment used for all experiments except the xLSTMAD extraction. It includes TSB-AD at
commit `e0975a5f7d3e65ab77e9fab24d1b5b51acda8f48`. xLSTMAD was trained in a separate environment:

```bash
pip install -r requirements-xlstmad.txt
pip install --no-deps "TSB_AD @ git+https://github.com/TheDatumOrg/TSB-AD.git@e0975a5f7d3e65ab77e9fab24d1b5b51acda8f48"
```

Its sLSTM kernel is compiled on first use and needs the CUDA toolkit (`nvcc`) on `PATH` and `CUDA_HOME`.

## Data

```bash
bash download.sh
```

This writes to `data/`:

- `TSB-AD-M/`: https://www.thedatum.org/datasets/TSB-AD-M.zip
- `TSB-AD-M-Eva.csv`: the 180-series Evaluation split, `Datasets/File_List/TSB-AD-M-Eva.csv` of TSB-AD at commit `e0975a5`
- `SMD/interpretation_label/`, `SMD/test_label/`: `ServerMachineDataset/` of
  https://github.com/NetManAIOps/OmniAnomaly at commit `7fb0e0acf89ea49908896bcc9f9e80fcfff6baf4`

## Reproduction

1. Channel-wise evidence (GPU). For each detector configuration:

   ```bash
   python extract.py --detector CNN_nonorm --nproc 2
   ```

   This writes `evidence/<detector>/<series>.npy` (T x C) and `evidence/<detector>/native_check.csv`, the relative
   maximum difference between the native channel reduction of E (mean; sum for OmniAnomaly and StreamVAE) and the
   detector's `decision_function`. Tables 1, 2, C.1 and C.2 use `CNN_nonorm`, `LSTMAD_nonorm`,
   `StreamVAE`, `OmniAnomaly`, `TranAD`, `xLSTMAD` (`--nproc 1`), `TimesNet`, `FITS`, `USAD_nonorm` and
   `AnomalyTransformer_nonorm`. Figure 1 uses `CNN_nonorm`, `LSTMAD_nonorm`, `TranAD_nonorm`, `StreamVAE`,
   `TimesNet_nonorm`, `OFA_nonorm`, `xLSTMAD`, `OmniAnomaly_nonorm`, `FITS` and `USAD_nonorm`.
   The suffix `_nonorm` builds the detector's TSB-AD dataset class with `normalize=False`.

2. Fusion and metrics (CPU):

   ```bash
   python evaluate.py --nproc 32
   ```

   This writes `results/metrics/<detector>.csv` with the TSB-AD metrics of the native score and of the kurtosis,
   uniform, max, top-3 and top-10% fusion for every series, and `results/metrics/random.csv` for the i.i.d. random score.

3. Paper items:

   | Command | Paper item | Output in `results/` |
   |---|---|---|
   | `python table1.py` | Table 1 | `table1.csv` |
   | `python table2.py` | Table 2 | `table2.csv`, `table2_per_detector.csv`, `table2_means.csv` |
   | `python figure1.py --nproc 8` | Figure 1 and the statistics of Section 6.3 | `figure1.pdf`, `figure1.png`, `figure1_stats.json`, `figure1_smd_events.csv` |
   | `python sparsity.py --nproc 8` | Section 6.3.4 (gain by informative-channel sparsity) | `sparsity.json`, `sparsity_pairs.csv` |
   | `python appendix_a.py --nproc 8` | Appendix A.2 (old-alignment re-scoring, extraction check) | `appendix_a.json` |
   | `python appendix_b.py` | Table B.1 and Appendix B | `appendix_b.json` |
   | `python appendix_c.py` | Tables C.1 and C.2 | `table_c1.csv`, `table_c1_cells.csv`, `table_c2.csv` |

All scripts take `--data`, `--file-list`, `--evidence` and `--out` (defaults: `data/TSB-AD-M`, `data/TSB-AD-M-Eva.csv`,
`evidence`, `results`); `figure1.py` also takes `--smd` (default `data/SMD`). `appendix_b.py` needs no data.

## License

MIT (`LICENSE`). `extract.py` adapts scoring code from TSB-AD, which is licensed under the Apache License 2.0
(`LICENSE-TSB-AD`).
