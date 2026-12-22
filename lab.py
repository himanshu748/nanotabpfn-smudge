"""Run one paired real-data experiment without retraining."""
import argparse
from pathlib import Path

import torch
from evaluate import TASKS, tables, predict
from train import NanoTabPFN


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=[t[0] for t in TASKS], default="Iris")
    parser.add_argument("--seed", type=int, choices=range(10), default=0)
    args = parser.parse_args()
    models = []
    for arm in ["baseline", "changed"]:
        model = NanoTabPFN(arm == "changed").eval()
        model.load_state_dict(torch.load(Path(arm+".pt"), weights_only=True, map_location="cpu"))
        models.append(model)
    print(args.task, "split", args.seed, "| probabilities computed from weights")
    print("Level   Context +   True rate   Course mean   Variant mean   Course error   Variant error")
    for task, seed, level, x, labels, q, truth in tables():
        if (task,seed) != (args.task,args.seed):
            continue
        inputs = [torch.from_numpy(t)[None] for t in (x,labels,q)]
        p, r = [predict(model, *inputs)[0] for model in models]
        actual = torch.from_numpy(truth)
        print(f"{level:5} {int(labels.sum()):11} {truth.mean():11.3f} {p.mean():13.3f}"
              f" {r.mean():14.3f} {(p-actual).square().mean():14.4f} {(r-actual).square().mean():15.4f}")
        print("Confident mistakes", int(((p-actual).abs() >= .9).sum()), "vs",
              int(((r-actual).abs() >= .9).sum()))


if __name__ == "__main__":
    main()
