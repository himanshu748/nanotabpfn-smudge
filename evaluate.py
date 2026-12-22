"""Evaluate frozen checkpoints on paired real-data tasks. No download or fitting of neural weights."""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from sklearn import datasets
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from train import NanoTabPFN

LEVELS = [0, 4, 8, 12]
TASKS = [
    ("Iris", datasets.load_iris, [0, 2], 0),
    ("Wine", datasets.load_wine, [6, 9], 0),
    ("Digits", datasets.load_digits, [19, 44], 1),
    ("Tumour", datasets.load_breast_cancer, [7, 20], 0),
    ("Diabetes", datasets.load_diabetes, [2, 8], None),
]


def split(pos, neg, level):
    return np.r_[pos[:20], neg[:20]], np.r_[pos[20:50], neg[20:50]]


def perturb(a, b, level, seed):
    # Nested edits isolate damage from additional mistaken annotations.
    indices = np.random.default_rng(700+seed).permutation(40)[:level]
    b[indices] = 1-b[indices]
    return a, b


def tables():
    for name, loader, pair, positive in TASKS:
        X, labels = loader(return_X_y=True)
        y = labels > 150 if name == "Diabetes" else labels == positive
        X = X[:, pair].astype(np.float32)
        for seed in range(10):
            gen = np.random.default_rng(500 + seed)
            pos, neg = [gen.permutation(np.flatnonzero(y == v)) for v in (1, 0)]
            for level in LEVELS:
                context, query = split(pos, neg, level)
                assert len(context) == 40 and len(query) == 60
                assert len(set(context) | set(query)) == 100
                a, b = perturb(X[context].copy(), y[context].astype(np.float32), level, seed)
                yield name, seed, level, a, b, X[query], y[query].astype(np.float32)


@torch.inference_mode()
def predict(net, x, labels, query):
    return net(x, labels, query).softmax(-1)[:, :, 1]


def evaluate():
    cases = list(tables())
    x, labels, queries, targets = [torch.from_numpy(np.stack(field))
                                   for field in list(zip(*cases))[3:]]
    scores = {}
    manifest = {}
    for arm in ("baseline", "changed"):
        model = NanoTabPFN(arm == "changed").eval()
        file = Path(arm+".pt")
        manifest[arm] = hashlib.sha256(file.read_bytes()).hexdigest()
        model.load_state_dict(torch.load(file, map_location="cpu", weights_only=True))
        scores[arm] = torch.cat([predict(model, *batch) for batch in
            zip(x.split(10), labels.split(10), queries.split(10))]).numpy()
        assert np.isfinite(scores[arm]).all()
        # A query must not depend on its neighbors, or the context row order.
        short = predict(model, x[:4].flip(1), labels[:4].flip(1), queries[:4, :3])
        np.testing.assert_allclose(short.numpy(), scores[arm][:4, :3], atol=2e-5)
    records = []
    for index, (name, seed, level, a, b, q, y) in enumerate(cases):
        ref = make_pipeline(StandardScaler(), LogisticRegression()).fit(a, b)
        probabilities = {arm: v[index] for arm, v in scores.items()}
        probabilities["logistic"] = ref.predict_proba(q)[:, 1]
        probabilities["constant"] = np.full(len(q), b.mean())
        for arm, prob in probabilities.items():
            records.append(dict(dataset=name, seed=seed, level=level, arm=arm,
                brier=float(np.mean((prob-y)**2)), accuracy=float(np.mean((prob >= .5) == y)),
                signed_bias=float(np.mean(prob-y)), predicted_rate=float(prob.mean()),
                true_rate=float(y.mean()), high_confidence_errors=int(np.sum(abs(prob-y) >= .9))))
    with open("splits.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=records[0])
        writer.writeheader()
        writer.writerows(records)
    result = {}
    for level in LEVELS:
        subset = [r for r in records if r["level"] == level]
        row = {}
        for arm in ("baseline", "changed", "logistic", "constant"):
            values = [r for r in subset if r["arm"] == arm]
            row[arm] = {k:round(float(np.mean([r[k] for r in values])), 6)
                        for k in list(values[0])[4:]}
        row["by_task"] = {}
        for name, *_ in TASKS:
            a, b = [[r["brier"] for r in subset if r["dataset"] == name and r["arm"] == arm]
                    for arm in ("baseline", "changed")]
            row["by_task"][name] = [round(float(np.mean(a)), 6), round(float(np.mean(b)), 6),
                                    int(np.sum(np.array(b) < a))]
        result[str(level)] = row
        print(level, [row[a]["brier"] for a in ("baseline","changed","logistic","constant")],
              row["by_task"], flush=True)
    Path("results.json").write_text(json.dumps(dict(sha256=manifest, results=result), indent=2)+"\n")


if __name__ == "__main__":
    evaluate()
