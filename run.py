import argparse
import json

from exp.exp_anomaly_detection import Exp_Anomaly_Detection

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="GLoRe: unsupervised multivariate time-series anomaly detection")
    parser.add_argument("--mode", choices=["train", "test", "train_test"], default="train_test")
    parser.add_argument("--data", required=True, help="dataset name, i.e. the CSV stem listed in DETECT_META.csv")
    parser.add_argument("--root_path", default="./dataset", help="folder with DETECT_META.csv and data/<name>.csv")
    parser.add_argument("--config", default=None, help="default: ./configs/<data>.json, the setting reported in the paper")
    parser.add_argument("--save_path", default="./results")
    parser.add_argument("--seed", type=int, default=None, help="default: the seed stored in the config")
    parser.add_argument("--gpu", type=int, default=0)
    args = parser.parse_args()

    args.config = args.config or f"./configs/{args.data}.json"
    with open(args.config) as f:
        config = json.load(f)
    if args.seed is None:
        args.seed = config.get("seed", 2026)
    exp = Exp_Anomaly_Detection(args, config)
    if args.mode in ("train", "train_test"):
        exp.train()
    if args.mode in ("test", "train_test"):
        exp.test()
