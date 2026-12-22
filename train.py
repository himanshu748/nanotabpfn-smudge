"""Independent CPU implementation of the Prior Labs teaching notebook's small model."""
import argparse
import json
from pathlib import Path
import time

import torch
from torch import nn
import torch.nn.functional as F

torch.set_num_threads(1)
WIDTH = 48


class CellBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.across = nn.MultiheadAttention(WIDTH, 4, batch_first=True)
        self.down = nn.MultiheadAttention(WIDTH, 4, batch_first=True)
        self.mix = nn.Sequential(nn.Linear(WIDTH, 192), nn.GELU(), nn.Linear(192, WIDTH))
        self.norm = nn.ModuleList(nn.LayerNorm(WIDTH) for _ in range(3))

    def forward(self, cells, support):
        b, r, c, d = cells.shape
        table = cells.flatten(0, 1)
        within = self.across(table, table, table, need_weights=False)[0]
        table = self.norm[0](within + table).view(b, r, c, d)
        fields = table.transpose(1, 2).flatten(0, 1)
        memory = fields[:, :support]
        update = self.down(fields, memory, memory, need_weights=False)[0]
        z = self.norm[1](fields + update)
        z = self.norm[2](z + self.mix(z))
        return z.view(b, c, r, d).transpose(1, 2)


class NanoTabPFN(nn.Module):
    def __init__(self, changed=False):
        super().__init__()
        self.changed = changed
        self.feature = nn.Linear(1, WIDTH)
        self.label = nn.Linear(1, WIDTH)
        self.blocks = nn.ModuleList([CellBlock(), CellBlock()])
        self.head = nn.Sequential(nn.Linear(WIDTH, 192), nn.GELU(), nn.Linear(192, 2))

    def forward(self, context, labels, queries):
        n = labels.size(1)
        values = torch.cat((context, queries), dim=1)
        center = context.mean(dim=1, keepdim=True)
        scale = context.std(dim=1, keepdim=True)
        z = (values - center) / (scale + 1e-8)
        tokens = F.pad(labels.float().mul(2).sub(1), (0, queries.size(1)))
        hidden = torch.cat((self.feature(z[..., None]), self.label(tokens[..., None, None])), dim=2)
        for block in self.blocks:
            hidden = block(hidden, n)
        return self.head(hidden[:, n:, -1, :])


def lesson(changed, extra):
    intercept, slope = torch.randn(32, 1), torch.randn(32, 1)
    horizontal = torch.randn(32, 50)
    line = intercept + horizontal * slope
    vertical = line + torch.randn_like(horizontal)
    measurement = vertical + 0.1 * torch.randn_like(vertical)
    cutoff = line
    targets = (measurement > cutoff).float()
    n = int(torch.randint(10, 48, ()))
    given = targets[:, :n].clone()
    if changed:
        # Corrupt only the support labels. All scored answers stay untouched.
        p = .30 * torch.rand(32, 1, generator=extra)
        flip = torch.rand(32, n, generator=extra) < p
        given[flip] = 1 - given[flip]
    x = torch.stack((horizontal, vertical), dim=2)
    return x[:, :n], given, x[:, n:], targets[:, n:].long()


def train(arm, steps, seed):
    torch.manual_seed(seed)
    extra = torch.Generator().manual_seed(seed + 1000)
    changed = arm == "changed"
    net = NanoTabPFN(changed)
    opt = torch.optim.AdamW(net.parameters(), lr=.001)
    decay = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    trace = []
    start = time.perf_counter()
    for step in range(1, steps+1):
        train_x, train_y, query, target = lesson(changed, extra)
        opt.zero_grad(set_to_none=True)
        logits = net(train_x, train_y, query)
        loss = F.cross_entropy(logits.flatten(0, 1), target.flatten())
        if not torch.isfinite(loss):
            raise ArithmeticError("nonfinite loss")
        loss.backward()
        opt.step()
        decay.step()
        if step in (1, 10, steps) or step % 75 == 0:
            trace.append(dict(step=step, loss=round(loss.item(), 6),
                              seconds=round(time.perf_counter()-start, 2)))
            print(arm, trace[-1], flush=True)
    torch.save(net.state_dict(), arm+".pt")
    Path(arm+".json").write_text(json.dumps(dict(seed=seed, steps=steps,
        tables=32*steps, torch=torch.__version__, parameters=sum(p.numel() for p in net.parameters()),
        trace=trace), indent=2)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("arm", choices=["baseline", "changed"])
    parser.add_argument("--steps", type=int, default=750)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    train(args.arm, args.steps, args.seed)
