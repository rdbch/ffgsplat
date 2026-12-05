# 044 — multi-view track aggregation (plan, 2026-12-04, not implemented)

Goal: each point reads its image features from K views (its track), not only its EDGS reference view.
A permutation-invariant, attention-based set aggregator (Set Transformer SAB + CLS-style point token)
merges the K views per level; the rest of 041 (fusion cross-attention, neck, heads) is unchanged.

Flag: `input.image_stream_tracks=K` (0 = off = today, exactly; proposed K = 4). Off: no new modules,
same code paths, old checkpoints load strictly.

```
views of point i:  t_1 … t_K        (image feature at its pixel + "where-from" vector φ(γ_j))
X = [ h0 ; t_1 … t_K ]              per level l = 1..6
X = self-attention(X) × 2           masked for padded views
T_l = mean_j t_jl + Linear(LN(X[0]))   Linear zero-init → K=1 is exactly 041's token
T_1..T_6 → existing LevelCrossAttention blocks (unchanged)
```

## 1. `models/image_fusion.py` — the aggregator
```diff
 class _Attn:
-    def forward(self, x, ctx):
+    def forward(self, x, ctx, key_mask=None):        # padded views → -inf in the scores
 ...
+class TrackAggregator(nn.Module):
+    """Per level l: X = [h0 ; t_1l … t_Kl] (t_jl += φ(γ_j)), 2 self-attention blocks (masked),
+    T_l = mean_j t_jl + Linear(LN(X[0]))   ← Linear zero-init: K=1 gives exactly 041's token."""
+    # φ: MLP 4 → 64 → d on γ_j = [is_anchor, cos∠(ray_j, ray_anchor), sin∠, log(dist_j / dist_anchor)]
+    #   (independent of rotation and scale, so the scene augmentation does not matter)
 class LevelCrossAttention:
-    def __init__(..., grad_checkpoint=True):
+    def __init__(..., grad_checkpoint=True, tracks=0, track_layers=2):
+        self.track_agg = TrackAggregator(dim, heads, mlp_ratio, track_layers) if tracks > 1 else None
-    def _run(self, geom, levels):
+    def _run(self, geom, levels, mask=None, gamma=None):   # levels [n, K, C] when tracks are on
+        # tokens [n, K, 6, d] → track_agg → [n, 6, d] → the existing cross-attention blocks (unchanged)
-    def forward(self, geom, image_feat, drop_image=False):
+    def forward(self, geom, image_feat, drop_image=False, tracks=None):
```
New parameters: about 1.43 M at d = 288 (2 blocks × 0.66 M + readout 0.08 M + φ 0.02 M), shared over
the 6 levels.

## 2. `models/point_model.py`
```diff
+        image_tracks: int = 0, image_track_layers: int = 2,   → passed to LevelCrossAttention
-            out = self.image_xattn(out, image_feat, drop_image=...)
+            out = self.image_xattn(out, image_feat, drop_image=..., tracks=point.pop("image_tracks", None))
```

## 3. `core/trainer.py` — tracks built at each step (no EDGS re-run)
```diff
+    def _tracks(self, scene, coord, ref, views):
+        """Tracks are drawn only from the views already encoded this step (the reference views minus
+        the step's targets), so eval frames and targets can never enter a track.
+        - project every point into those views
+        - depth test: min-depth z-buffer per 8×8-pixel cell, built from the same points, 3 % tolerance
+        - anchor = the EDGS ref view if it is allowed, else the nearest visible view
+        - the other K−1 = the nearest visible cameras
+        → slot [P, K], uv [P, K, 2], mask [P, K], γ [P, K, 4]"""
     def _image_features(self, scene, ref, exclude=None, ...):
+        if K > 1: the encoder gathers at P·K (slot, uv) pairs → stored bf16 [P, K, 896] in point["image_tracks"]
+                  no-view flag = "no visible view" (today: "ref view excluded")
     _forward_backward / eval_scene: pass the scene-frame coord to _image_features
     init_from: with tracks on, missing `image_xattn.track_agg.*` keys are allowed (everything else stays strict)
                → can start from the 2470 checkpoint
```

## 4. `data/edgs_points.py` — config fields (defaults = off)
```diff
+    image_stream_tracks: int = 0
+    image_stream_track_layers: int = 2
+    image_stream_track_cell: int = 8          # z-buffer cell, px
+    image_stream_track_depth_tol: float = 0.03
```

## 5. New config: `jobs/ffgsplat_044_tracks_submit.sh`
- Same as `jobs/ffgsplat_041_2k_submit.sh`, plus `input.image_stream_tracks=${TRACK_K:-4}`.
- `INIT_FROM=<2470 ckpt>` optional (otherwise from scratch).
- `MODE=smoke` = 30-step memory smoke; `DRY=1` prints settings, submits nothing.

## 6. Checks: `scripts/044_check_tracks.py` + `jobs/check_044.slurm`
- K = 1 output identical to 041;
- view order does not change the output (permutation invariance);
- padding does not change the output;
- no target or eval view ever appears in a track;
- parameter count as stated;
- peak memory.

## 7. `docs/research_log.md`
Entry 044, "implemented, not run".

## Memory
Image samples grow K-fold: ~8 GB bf16 at K = 4 (~1.1 M points), plus the same for gradients. The
smoke run decides whether it fits.

## Open choices
- K = 4;
- aggregation per level (6 sets per point) vs per view (6× cheaper);
- view selection: nearest cameras (both train and eval) vs random in training.

Nothing is launched without an explicit go.
