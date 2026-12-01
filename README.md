# GLoRe

Official PyTorch implementation of **GLoRe** (*Look Globally, Reconstruct Locally: Spectral Memory-Guided Masking for
Multivariate Time Series Anomaly Detection*).

GLoRe is a compact masked-reconstruction model (about 0.18 M parameters with the default configuration). Each channel
is embedded independently in the time domain, while a small set of learnable global tokens summarises the spectrum of
every channel's window and exchanges information across channels. Every time step then reads this spectral memory
through a gated cross-attention before the window is reconstructed.

```
spectral path   x -> InstanceNorm -> rFFT -> bin tokens [Re, Im, log(1+|X|)]
                  -> K learnable global tokens cross-attend to the bins            => memory (per channel, K x D)
                  -> channel fusion: for each global token, attention across channels
temporal path   x -> RevIN -> per-channel convolutional embedding                  => tokens (per channel, L x D)
fusion          each time step cross-attends to the memory of its channel (gated residual + FFN)
decoder         linear map over time (L -> L), linear D -> 1, RevIN de-normalisation
```

The architecture and the training settings are the same for every dataset. The two loss weights and the seed are stored
per dataset in `configs/<dataset>.json`, see [Settings of the reported results](#settings-of-the-reported-results).

## Requirements

```
pip install -r requirements.txt
```

Tested with Python 3.10, PyTorch 2.4.1 (CUDA 12.1), NumPy 2.2, pandas 2.3, scikit-learn 1.7 on one NVIDIA A100.

## Data

We use the pre-processed multivariate anomaly-detection datasets of the CATCH / TAB benchmark
([CATCH](https://github.com/decisionintelligence/CATCH), [TAB](https://github.com/decisionintelligence/TAB)), with
their train / test boundaries (`train_lens` in `DETECT_META.csv`). The pre-processed data can be downloaded from

* CATCH: [OneDrive](https://1drv.ms/u/c/801ce36c4ff3f93b/EVTDLHyvegpEn_Oxa6ZiuFIBjTsKk6m9JldUqWDqvrVCnQ?e=P2T3Vc) or
  [BaiduCloud](https://pan.baidu.com/s/1W7UoAWKZjoukSZ74FTipYA?pwd=2255)
* TAB: [Google Drive](https://drive.google.com/file/d/1V5BAHWBKU8uih3hE1R7WdF6_crZlIbQT/view?usp=drive_link)

Take the CSV files of MSL, PSM, SMD and SWAT from the anomaly-detection folder of the archive. SWAN (NeurIPS-TS, 38
channels, 120,000 points, the first 60,000 for training) has to be provided in the same long format. Place them as:

```
dataset/
├── DETECT_META.csv          # provided here (train / test boundaries of the five datasets)
└── data/
    └── MSL.csv  PSM.csv  SMD.csv  SWAT.csv  SWAN.csv
```

Each CSV is read once and cached as `.npy` under `dataset/cache/`.

## Usage

Train and test one dataset. The seed and the loss weights are read from `configs/<dataset>.json`:

```
python run.py --data MSL --gpu 0
```

All five datasets:

```
bash scripts/run_all.sh 0
```

`--seed` and `--config` override the stored values, e.g. `--config configs/default.json --seed 2028`.

Outputs are written to `results/<dataset>/seed_<seed>/`: `checkpoint.pth` (selected epoch), `train_log.json`,
`test_scores.npy` and `metrics.json`. `python scripts/summarize.py` prints the table.

## Settings of the reported results

Each row of the main table is a **single run** with the following seed and loss weights:

| Dataset | seed | `unmasked_loss_weight` (λ_u) | `frequency_loss_weight` (λ_f) | VUS-ROC | VUS-PR |
|---|---|---|---|---|---|
| MSL  | 2027 | 0    | 0.01 | 0.683 | 0.246 |
| PSM  | 2026 | 0    | 0    | 0.675 | 0.504 |
| SMD  | 2027 | 0.2  | 0    | 0.815 | 0.174 |
| SWaT | 2027 | 0.1  | 0.05 | 0.818 | 0.631 |
| SWAN | 2027 | 0.05 | 0.01 | 0.952 | 0.935 |

* For MSL, PSM, SMD and SWAN, (λ_u, λ_f) was chosen on the 4 × 4 grid {0, 0.05, 0.1, 0.2} × {0, 0.01, 0.05, 0.1} by the sum
  of VUS-ROC and VUS-PR **on the test split**, with the seed of the table. SWaT uses the default (0.1, 0.05).
* The seed is not the same for all datasets, and only one seed per dataset was used in the search.
* `configs/default.json` is the default setting (0.1, 0.05). With it, the mean over seeds 2026, 2027 and 2028 on the five
  datasets is 0.762 VUS-ROC and 0.477 VUS-PR.

## Protocol

* **Split.** The training part is `[0, train_lens)` of each series. Its last 20 % is held out for validation; the
  scaler (per-channel mean and standard deviation) is fitted on the first 80 % only.
* **Training.** Windows of 192 steps with stride 4. In every window 6 random patches of 8 steps are masked (set to 0); the
  starts are uniform, so the patches may overlap, and the same steps are masked in all channels. The loss is the masked
  MSE + λ_u x the MSE over the window + λ_f x the mean squared error of the (unnormalised) rFFT. AdamW, learning rate 1e-3
  with a one-cycle schedule over 20 epochs, mixed precision, gradient clipping at 1.0.
* **Epoch selection.** Early stopping with patience 5 on the validation loss; the epoch with the lowest validation loss is
  tested. Test labels are not used to select the epoch; they are used to choose λ_u and λ_f as described above.
* **Scoring.** The test part is cut into non-overlapping 192-step windows (an incomplete tail is not scored). Each
  window is reconstructed four times with complementary masks, so that every time step is masked exactly once; its
  score is the squared reconstruction error averaged over channels plus 0.05 x the spectral error of that window.
* **Metrics.** AUC-ROC, AUC-PR, R-AUC-ROC, R-AUC-PR, VUS-ROC and VUS-PR, computed with the code of the CATCH / TAB
  benchmark (`metrics/vus_metrics.py`, copied unchanged); the sliding window of the range-based measures is the median
  length of the anomaly segments, and twice that for VUS. On SWAN, VUS is computed with a window of 100 by
  `RangeAUC_volume_opt` (`metrics/vus_opt.py`, 250 thresholds) instead, so it is not comparable with the other datasets.

## Repository layout

```
run.py                          entry point
configs/<dataset>.json          seed and loss weights of the reported results
configs/default.json            default setting
data_provider/data_loader.py    reading the benchmark CSVs, split, scaler, windows
models/GLoRe.py                 the model
exp/exp_anomaly_detection.py    training, epoch selection, scoring, evaluation
metrics/                        the six measures (VUS code from CATCH / TAB, vus_opt.py for SWAN)
scripts/                        run_all.sh, summarize.py
```

## Acknowledgements

The datasets, splits and evaluation code follow CATCH (Wu et al., ICLR 2025) and TAB (Qiu et al., PVLDB 2025). The
range-based and VUS measures are those of Paparrizos et al. (PVLDB 2022).
