import os, time, torch, torch.distributed as dist
backend = os.environ["BACKEND"]
torch.cuda.set_device(0)
dist.init_process_group(backend)
r = dist.get_rank()
x = torch.full((16 * 2**20,), float(r + 1), device="cuda")  # 64 MB fp32
buf = x if backend == "nccl" else x.cpu()
for _ in range(3):
    dist.all_reduce(buf)
torch.cuda.synchronize(); dist.barrier()
t = time.time()
for _ in range(10):
    dist.all_reduce(buf)
torch.cuda.synchronize()
dt = (time.time() - t) / 10
buf.fill_(r + 1); dist.all_reduce(buf)
print(f"[{backend} rank {r}] {torch.cuda.get_device_name()} {os.environ['CUDA_VISIBLE_DEVICES']}: "
      f"sum ok={bool((buf == 3).all())}, 64MB all-reduce {dt*1e3:.1f} ms")
dist.destroy_process_group()
