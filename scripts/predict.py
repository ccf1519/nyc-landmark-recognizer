#!/usr/bin/env python3
"""Name the NYC landmark in one or more photos, using a model trained by train.ipynb.

Usage:
    python scripts/predict.py my_photo.jpg
    python scripts/predict.py photos/*.jpg --model efficientnet_b0 --top 5

Prints the top-k landmarks with their probabilities. Works with JPEG/PNG and, if
pillow-heif is installed, iPhone HEIC photos. Uses the GPU if one is available.
"""
import argparse
import json
import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models, transforms

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from landmark_data import load_image  # applies the EXIF rotation phone cameras store


class SmallCNN(nn.Module):
    """The from-scratch baseline (same architecture as in train.ipynb)."""
    def __init__(self, n_classes):
        super().__init__()
        def block(i, o):
            return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(inplace=True),
                                 nn.Conv2d(o, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(inplace=True),
                                 nn.MaxPool2d(2))
        self.features = nn.Sequential(block(3, 32), block(32, 64), block(64, 128), block(128, 256))
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.5), nn.Linear(256, n_classes))

    def forward(self, x):
        return self.head(self.features(x))


def build(name, n):
    if name in ("resnet50", "resnet50_scratch"):
        m = models.resnet50()
        m.fc = nn.Sequential(nn.Dropout(0.3), nn.Linear(m.fc.in_features, n))
    elif name == "efficientnet_b0":
        m = models.efficientnet_b0()
        m.classifier = nn.Sequential(nn.Dropout(0.3), nn.Linear(m.classifier[1].in_features, n))
    else:
        m = SmallCNN(n)
    return m


def main():
    ap = argparse.ArgumentParser(description="Recognize NYC landmarks in photos.")
    ap.add_argument("images", nargs="+", type=Path)
    ap.add_argument("--model", default="resnet50", choices=["resnet50", "efficientnet_b0", "resnet50_scratch", "smallcnn"])
    ap.add_argument("--results", default=ROOT / "results", type=Path, help="folder with the .pt weights")
    ap.add_argument("--top", type=int, default=3)
    args = ap.parse_args()

    classes = json.loads((args.results / "metrics.json").read_text().replace("NaN", "null"))["classes"]
    weights = args.results / f"{args.model}.pt"
    if not weights.exists():
        sys.exit(f"{weights} not found: run train.ipynb first (see README)")
    device = ("cuda" if torch.cuda.is_available() else
              "mps" if torch.backends.mps.is_available() else "cpu")
    model = build(args.model, len(classes))
    model.load_state_dict(torch.load(weights, map_location="cpu"))
    model.to(device).eval()

    tf = transforms.Compose([transforms.Resize(257), transforms.CenterCrop(224), transforms.ToTensor(),
                             transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
    nice = lambda c: c.replace("_", " ").title().replace("Nypl", "NYPL").replace("St Patricks", "St. Patrick's")
    for path in args.images:
        with torch.no_grad():
            p = F.softmax(model(tf(load_image(path)).unsqueeze(0).to(device)), 1)[0].cpu()
        top = p.topk(min(args.top, len(classes)))
        print(f"{path.name}:")
        for v, i in zip(top.values, top.indices):
            print(f"  {nice(classes[i]):26s} {v.item():6.1%}")


if __name__ == "__main__":
    main()
