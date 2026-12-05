"""Checks the data-parallel trainer over a few real train steps (no logging /
saving). Run with torchrun via ddp_verify.slurm; prints PASS/FAIL per check."""
import os, sys
sys.path.insert(0, os.getcwd())  # repo root (run from there)

import torch, torch.distributed as dist
from omegaconf import OmegaConf
from configs import Config
import core.trainer as T

cfg = OmegaConf.merge(OmegaConf.structured(Config), OmegaConf.from_cli())
tr = T.Trainer(cfg)
tr.build_dataloaders(); tr.build_model(); tr.build_optimizer()
tr.log = lambda *a, **k: None
rank, ws = tr.rank, tr.world_size
assert ws > 1, "run with torchrun"
results = []

def gather(x):
    x = x.detach().to(tr.device, torch.float64).reshape(-1)
    out = [torch.empty_like(x) for _ in range(ws)]
    dist.all_gather(out, x)
    return out

def check(name, ok, detail=""):
    results.append((name, bool(ok)))
    if rank == 0:
        print(f"[{'PASS' if ok else 'FAIL'}] {name} {detail}", flush=True)

def flat_params():
    return torch.cat([p.detach().reshape(-1) for p in tr.model.parameters()])

# Weights identical at start (broadcast from rank 0).
g = gather(flat_params())
check("initial weights identical across ranks", all(torch.equal(g[0], x) for x in g[1:]))

# Record each rank's augmentation (transformed coords) and its local grads.
captured = {}
orig_augment = T.augment
def rec_augment(*a, **k):
    out = orig_augment(*a, **k)
    captured["coord"] = out[0][:1000].clone()
    return out
T.augment = rec_augment

orig_reduce = tr._all_reduce_grads
def rec_reduce():
    captured["local"] = torch.cat([p.grad.reshape(-1) for p in tr.model.parameters() if p.requires_grad]).clone()
    orig_reduce()
    captured["reduced"] = torch.cat([p.grad.reshape(-1) for p in tr.model.parameters() if p.requires_grad]).clone()
tr._all_reduce_grads = rec_reduce

tr.model.train()
batches = tr._train_batches()
for step in range(3):
    tr.step = step
    batch = next(batches)
    batch["means"], batch["colors"] = tr.means, tr.colors
    ids = batch["image_id"].to(tr.device)
    before = flat_params().clone()
    lr_used = tr.scheduler.get_last_lr()[0]
    m = tr.train_step(batch)
    after = flat_params()

    gi = gather(ids)
    check(f"step {step}: ranks got disjoint views", len(set(torch.cat(gi).tolist())) == sum(len(x) for x in gi),
          f"{[x.long().tolist() for x in gi]}")
    gc = gather(captured["coord"])
    check(f"step {step}: ranks got different augmentations", not torch.allclose(gc[0], gc[1]))

    gl, gr = gather(captured["local"]), gather(captured["reduced"])
    mean = torch.stack(gl).mean(0)
    err = (gr[0] - mean).abs().max().item() / (mean.abs().max().item() + 1e-30)
    check(f"step {step}: reduced grad == mean of local grads", err < 1e-5, f"(rel err {err:.1e})")
    check(f"step {step}: reduced grad identical across ranks", all(torch.equal(gr[0], x) for x in gr[1:]))
    check(f"step {step}: local grads differ between ranks", not torch.allclose(gl[0], gl[1]),
          f"(|g0|={gl[0].norm():.3g} |g1|={gl[1].norm():.3g} |mean|={mean.norm():.3g})")
    check(f"step {step}: logged grad_norm is the averaged grad's norm",
          abs(m["grad_norm"] - mean.norm().item()) < 1e-3 * mean.norm().item(), f"({m['grad_norm']:.4g})")

    glr = gather(torch.tensor(lr_used))
    check(f"step {step}: lr identical across ranks", all(torch.equal(glr[0], x) for x in glr[1:]), f"(lr {lr_used:.3e})")
    ga = gather(after)
    check(f"step {step}: weights changed and identical across ranks",
          not torch.equal(before, after) and all(torch.equal(ga[0], x) for x in ga[1:]),
          f"(max |dw|={(after - before).abs().max():.2e})")
    gloss = gather(torch.tensor(m["loss"]))
    check(f"step {step}: logged loss identical across ranks (averaged)", all(torch.equal(gloss[0], x) for x in gloss[1:]))

# LR schedule matches a fresh OneCycleLR with the same settings.
opt_cfg = cfg.optimizer
ref = torch.optim.lr_scheduler.OneCycleLR(
    torch.optim.SGD([torch.zeros(1, requires_grad=True)], lr=opt_cfg.lr), max_lr=opt_cfg.lr,
    total_steps=cfg.trainer.num_steps, pct_start=opt_cfg.warmup_pct, anneal_strategy="cos",
    cycle_momentum=False, div_factor=1.0 / opt_cfg.warmup_start_ratio,
    final_div_factor=opt_cfg.warmup_start_ratio / opt_cfg.final_lr_ratio)
for _ in range(3):
    ref.step()
check("lr after 3 steps matches reference OneCycleLR",
      abs(ref.get_last_lr()[0] - tr.scheduler.get_last_lr()[0]) < 1e-12,
      f"({tr.scheduler.get_last_lr()[0]:.4e})")

if rank == 0:
    print(f"\n{sum(ok for _, ok in results)}/{len(results)} checks passed", flush=True)
dist.destroy_process_group()
