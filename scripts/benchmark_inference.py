#!/usr/bin/env python3
"""Measure model size, compute and inference speed; writes results/inference_benchmark.csv.

For each of the four architectures in train.ipynb: parameters, GFLOPs per 224x224 image
(counted by torch.utils.flop_counter; 1 multiply-add = 2 FLOPs), latency at batch size 1
and throughput at batch size 32 on the best available device. Speed does not depend on
the trained weights, so randomly initialized models are timed.

Usage: python scripts/benchmark_inference.py [--device cpu]
"""
import argparse
import platform
import sys
import time
from pathlib import Path

import pandas as pd
import torch
from torch.utils.flop_counter import FlopCounterMode

sys.path.insert(0, str(Path(__file__).resolve().parent))
from predict import build  # the same architectures as train.ipynb

ROOT = Path(__file__).resolve().parent.parent
MODELS = {"SmallCNN (scratch)": "smallcnn", "ResNet-50 (scratch)": "resnet50_scratch",
          "ResNet-50 (fine-tuned)": "resnet50", "EfficientNet-B0 (fine-tuned)": "efficientnet_b0"}


def sync(device):
    if device == "cuda":
        torch.cuda.synchronize()
    elif device == "mps":
        torch.mps.synchronize()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default=None)
    ap.add_argument("--out", default=ROOT / "results" / "inference_benchmark.csv", type=Path)
    args = ap.parse_args()
    device = args.device or ("cuda" if torch.cuda.is_available() else
                             "mps" if torch.backends.mps.is_available() else "cpu")
    torch.manual_seed(0)
    rows = []
    for name, slug in MODELS.items():
        m = build(slug, 12).eval()
        with FlopCounterMode(display=False) as fc, torch.no_grad():
            m(torch.randn(1, 3, 224, 224))
        m = m.to(device)
        res = dict(model=name, params_M=sum(p.numel() for p in m.parameters()) / 1e6,
                   gflops=fc.get_total_flops() / 1e9)
        for bs, reps in [(1, 50), (32, 15)]:
            x = torch.randn(bs, 3, 224, 224, device=device)
            with torch.no_grad():
                for _ in range(10):          # warm-up
                    m(x)
                sync(device)
                t = time.perf_counter()
                for _ in range(reps):
                    m(x)
                sync(device)
                dt = (time.perf_counter() - t) / reps
            if bs == 1:
                res["latency_ms_bs1"] = dt * 1000
            else:
                res["images_per_s_bs32"] = bs / dt
        res.update(device=device, torch=torch.__version__, machine=platform.machine())
        rows.append(res)
        print(f"{name:30s} {res['params_M']:6.2f}M params {res['gflops']:5.2f} GFLOPs "
              f"{res['latency_ms_bs1']:6.1f} ms/img (bs 1) {res['images_per_s_bs32']:7.0f} img/s (bs 32)")
    pd.DataFrame(rows).to_csv(args.out, index=False)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
