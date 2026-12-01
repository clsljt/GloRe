# GLoRe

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
