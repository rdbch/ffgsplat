import sys, math, torch
ck_path, w_path, prev_path = sys.argv[1:4]
ck = torch.load(ck_path, map_location="cpu", weights_only=False)
prev = torch.load(prev_path, map_location="cpu", weights_only=False)
w = torch.load(w_path, map_location="cpu", weights_only=False)
ok = True
def bad(msg):
    global ok; ok = False; print("FAIL:", msg)
print("keys:", sorted(ck))
for k in ("step", "model", "optimizer", "scheduler", "config", "wandb_run_id", "rng"):
    if k not in ck: bad(f"missing {k}")
print("step", ck["step"], "wandb", ck["wandb_run_id"], "prev wandb", prev["wandb_run_id"])
if ck["step"] != 14999: bad("step != 14999")
if ck["wandb_run_id"] != "btbdet71": bad("wandb id")
# model: same keys/shapes as previous ckpt, finite, equal to weights file, actually changed
if set(ck["model"]) != set(prev["model"]): bad("model keys differ from prev")
n_par = 0; maxdiff = 0.0
for k, v in ck["model"].items():
    if v.shape != prev["model"][k].shape: bad(f"shape {k}")
    if v.is_floating_point():
        if not torch.isfinite(v).all(): bad(f"non-finite {k}")
        n_par += v.numel()
        maxdiff = max(maxdiff, (v.float() - prev["model"][k].float()).abs().max().item())
    if not torch.equal(v, w[k]): bad(f"weights file differs at {k}")
print("model floats", n_par, "max |delta| vs step 9999", maxdiff)
if maxdiff == 0: bad("model identical to previous ckpt")
# optimizer
st = ck["optimizer"]["state"]; nst = 0
for i, s in st.items():
    for kk, v in s.items():
        if torch.is_tensor(v) and v.is_floating_point():
            nst += v.numel()
            if not torch.isfinite(v).all(): bad(f"optimizer non-finite {i}.{kk}")
print("optimizer param groups", len(ck["optimizer"]["param_groups"]), "states", len(st), "floats", nst,
      "| prev states", len(prev["optimizer"]["state"]))
if len(st) != len(prev["optimizer"]["state"]): bad("optimizer state count")
sch = ck["scheduler"]
print("scheduler last_epoch", sch.get("last_epoch"), "total_steps", sch.get("total_steps"), "last_lr", sch.get("_last_lr"))
if sch.get("last_epoch") != 15000: print("note: last_epoch", sch.get("last_epoch"))
c = ck["config"]
print("cfg num_steps", c["trainer"]["num_steps"], "grid", c["trainer"]["point_grid_size"], "max_offset", c["head"]["max_offset"],
      "views", c["data"]["train_batch_size"], "opreg", c["trainer"]["opacity_reg"], "lr", c["optimizer"].get("lr"),
      "warmup", c["optimizer"].get("warmup_pct"), "mask", c["input"].get("point_mask_dir"))
print("rng keys", sorted(ck["rng"]), "cuda states", len(ck["rng"]["cuda"]))
print("ALL OK" if ok else "CHECK FAILED")
