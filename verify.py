"""Fast checks for evidence integrity, ablation isolation and information leakage."""
import csv
import hashlib
import json
from pathlib import Path
import torch
from train import NanoTabPFN, lesson

def draw(changed):
    torch.manual_seed(42)
    return lesson(changed, torch.Generator().manual_seed(1042))

plain = draw(False)
modified = draw(True)
for i in (0, 2):
    assert torch.equal(plain[i], modified[i])
assert not torch.equal(plain[1],modified[1])
assert torch.equal(plain[3],modified[3])
manifest = json.loads(Path("results.json").read_text())
for arm in ("baseline", "changed"):
    blob = Path(arm+".pt")
    assert hashlib.sha256(blob.read_bytes()).hexdigest() == manifest["sha256"][arm]
    net = NanoTabPFN(arm=="changed").eval()
    net.load_state_dict(torch.load(blob, weights_only=True, map_location="cpu"))
    x, y, q, _ = [t[:2] for t in plain]
    with torch.no_grad():
        out = net(x, y, q)
        assert torch.isfinite(net(torch.zeros_like(x), y, torch.zeros_like(q))).all()
        assert torch.allclose(net(x, y, q[:, :1]), out[:, :1], atol=2e-5)
        assert torch.allclose(net(x.flip(1), y.flip(1), q), out, atol=2e-5)
        assert not torch.allclose(net(x, 1-y, q), out)
with open("splits.csv") as f:
    rows = list(csv.DictReader(f))
assert len(rows) == len({(r["dataset"],r["seed"],r["level"],r["arm"]) for r in rows}) == 800
for level, summary in manifest["results"].items():
    for arm in ("changed", "baseline", "logistic", "constant"):
        subset = [float(r["brier"]) for r in rows if r["level"]==level and r["arm"]==arm]
        assert len(subset) == 50 and abs(sum(subset)/50 - summary[arm]["brier"]) < 1e-6
print("PASS | paired intervention, weights, queries, labels, row order, constant inputs, 800 records")
