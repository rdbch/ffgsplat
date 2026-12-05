"""Build the DL3DV scene cache (`dl3dv.cache_dir`) of a training config on CPU, so the training
job starts by reading it back (seconds) instead of building Parsers and points (tens of minutes).
Same overrides as `core.train_dl3dv` (the cache key ignores trainer / optimizer / wandb settings,
see `TrainerDL3DV._cache_key`); scenes are built in `dl3dv.cache_workers` processes.

    python scripts/035_build_scene_cache.py <the training overrides> dl3dv.cache_dir=DIR dl3dv.cache_workers=96
"""
import time

from omegaconf import OmegaConf

from core.trainer_dl3dv import DL3DVTrainConfig, TrainerDL3DV


def main():
    cfg = OmegaConf.merge(OmegaConf.structured(DL3DVTrainConfig), OmegaConf.from_cli())
    if cfg.dl3dv.cache_dir is None:
        raise SystemExit("set dl3dv.cache_dir")
    cfg.trainer.device = "cpu"
    cfg.trainer.cuda_memory_fraction = None
    cfg.data.train_num_workers = 0
    cfg.wandb.mode = "disabled"
    t0 = time.time()
    trainer = TrainerDL3DV(cfg)
    trainer.build_dataloaders()
    print(f"cache ready: key {trainer._cache_key()[0]}, {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
