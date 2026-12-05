#!/usr/bin/env python3
"""Download a DL3DV-10K batch (960P images + poses, COLMAP sparse model only). Stdlib + curl.

Per scene <hash> of DL3DV-valid.csv batch == --batch, minus the DL3DV-Benchmark scenes:
  1. DL3DV/DL3DV-ALL-960P/<batch>/<hash>.zip  -> <out>/<hash>/gaussian_splat/{images_4/, transforms.json}
     (downloaded to <out>/_tmp, unpacked, deleted)
  2. DL3DV/DL3DV-ALL-ColmapCache/<batch>/<hash>.zip -> only colmap/sparse/0/{cameras,images,points3D}.bin
     via HTTP range requests on the zip (the rest, ~400 GB of features/matches/database, is skipped)
     -> <out>/<hash>/gaussian_splat/sparse/0/
  3. checks: every transforms.json frame has its png (extra pngs only counted), every png 960x540, #images in images.bin, camera model
     -> <out>/<hash>/status.json; <out>/<hash>/DONE when everything passed.
Rerunning skips scenes with DONE; failed scenes are retried.

    python3 dl3dv_download.py --out $WORK/datasets/dl3dv_1k --batch 1K --workers 8
"""
import argparse, csv, json, os, shutil, struct, subprocess, sys, threading, time, traceback, zipfile, zlib
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

HF = "https://huggingface.co/datasets/DL3DV/{repo}/resolve/main/{batch}/{hash}.zip"
META = "https://raw.githubusercontent.com/DL3DV-10K/Dataset/main/cache/DL3DV-valid.csv"
BENCH_DIR = Path("/projects/hpc/radub/datasets/dl3dv")  # local DL3DV-Benchmark copy (140 scenes)
SPARSE = ("cameras.bin", "images.bin", "points3D.bin")
TOKEN = Path.home().joinpath(".cache/huggingface/token").read_text().strip()


_LOCK = threading.Lock()
_STATE = {"last": 0.0, "pause_until": 0.0}
HUB_MIN_INTERVAL = 3.0  # s between Hub /resolve/ calls over all workers (<= ~100 per 5 min)


def _hub_wait():
    with _LOCK:
        now = time.time()
        t = max(_STATE["last"] + HUB_MIN_INTERVAL, _STATE["pause_until"], now)
        _STATE["last"] = t
    time.sleep(max(0.0, t - time.time()))


def _hub_pause(seconds):
    with _LOCK:
        _STATE["pause_until"] = max(_STATE["pause_until"], time.time() + seconds)
    print(f"rate limited: all Hub requests paused {seconds:.0f} s", flush=True)


def resolve(url, tries=8):
    """Signed CDN URL for a Hub file (one rate-limited /resolve/ request); range requests then go to the CDN."""
    for t in range(tries):
        _hub_wait()
        r = subprocess.run(["curl", "-sS", "-I", "-H", f"Authorization: Bearer {TOKEN}", "--connect-timeout", "30",
                            "-o", "/dev/stdout", "-w", "\n%{http_code} %{redirect_url}", url], capture_output=True)
        out = r.stdout.decode(errors="ignore")
        code, _, loc = out.strip().rsplit("\n", 1)[-1].partition(" ")
        if code in ("301", "302", "303", "307", "308") and loc:
            if loc.startswith("/"):
                loc = "https://huggingface.co" + loc
            if "huggingface.co" in loc.split("/")[2]:
                url = loc  # relative/internal hop, resolve again
                continue
            return loc
        if code == "429":
            ra = [l.split(":", 1)[1].strip() for l in out.splitlines() if l.lower().startswith("retry-after:")]
            _hub_pause(float(ra[0]) if ra and ra[0].isdigit() else 60 * 2 ** min(t, 3))
            continue
        if code == "200":
            return url  # served directly (small file), use with auth
        time.sleep(10 * (t + 1))
    raise RuntimeError(f"resolve {url} failed: {out[-300:]}")


def curl(url, out=None, rng=None, tries=6, auth=False):
    cmd = ["curl", "-sS", "-L", "--fail", "--retry", "5", "--retry-delay", "5", "--connect-timeout", "30"]
    if auth:
        cmd += ["-H", f"Authorization: Bearer {TOKEN}"]
    if rng:
        cmd += ["-r", rng]
    if out:
        cmd += ["-C", "-", "-o", str(out)]
    for t in range(tries):
        r = subprocess.run(cmd + [url], capture_output=True)
        if r.returncode == 0:
            return r.stdout
        if out and r.returncode == 33:  # range not satisfiable on resume = already complete
            return b""
        err = r.stderr.decode()
        if "403" in err or "401" in err:
            raise PermissionError(err[-300:])  # signed URL expired -> caller re-resolves
        time.sleep(10 * (t + 1))
    raise RuntimeError(f"curl {url[:120]} [{rng}] failed: {r.returncode} {r.stderr.decode()[-300:]}")


def hub_file(hub_url, fn):
    """Run fn(cdn_url), re-resolving once if the signed URL expired."""
    for attempt in range(3):
        cdn = resolve(hub_url)
        try:
            return fn(cdn)
        except PermissionError:
            if attempt == 2:
                raise


def zip_members_remote(url, want):
    """{member suffix: bytes} for the zip members ending in `want`, using range requests only."""
    tail = curl(url, rng="-65536")
    eocd = tail.rfind(b"PK\x05\x06")
    assert eocd >= 0, "no end of central directory"
    cd_size, cd_off = struct.unpack("<II", tail[eocd + 12:eocd + 20])
    if cd_off == 0xFFFFFFFF or cd_size == 0xFFFFFFFF:  # zip64
        loc = tail.rfind(b"PK\x06\x07")
        z64_off = struct.unpack("<Q", tail[loc + 8:loc + 16])[0]
        z64 = curl(url, rng=f"{z64_off}-{z64_off + 55}")
        cd_size, cd_off = struct.unpack("<QQ", z64[40:56])
    cd = curl(url, rng=f"{cd_off}-{cd_off + cd_size - 1}")
    found, i = {}, 0
    while (i := cd.find(b"PK\x01\x02", i)) >= 0:
        method, = struct.unpack("<H", cd[i + 10:i + 12])
        crc, csize, usize = struct.unpack("<III", cd[i + 16:i + 28])
        n, e, c = struct.unpack("<HHH", cd[i + 28:i + 34])
        off, = struct.unpack("<I", cd[i + 42:i + 46])
        name = cd[i + 46:i + 46 + n].decode()
        extra = cd[i + 46 + n:i + 46 + n + e]
        if 0xFFFFFFFF in (csize, usize, off):  # zip64 extra field
            j = 0
            while j < len(extra):
                hid, hlen = struct.unpack("<HH", extra[j:j + 4])
                if hid == 1:
                    vals = list(struct.unpack(f"<{hlen // 8}Q", extra[j + 4:j + 4 + hlen]))
                    if usize == 0xFFFFFFFF: usize = vals.pop(0)
                    if csize == 0xFFFFFFFF: csize = vals.pop(0)
                    if off == 0xFFFFFFFF: off = vals.pop(0)
                j += 4 + hlen
        for w in want:
            if name.endswith(w):
                found[w] = (name, method, crc, csize, usize, off)
        i += 46 + n + e + c
    out = {}
    for w, (name, method, crc, csize, usize, off) in found.items():
        blob = curl(url, rng=f"{off}-{off + 30 + len(name.encode()) + 4096 + csize - 1}")
        n, e = struct.unpack("<HH", blob[26:30])
        data = blob[30 + n + e:30 + n + e + csize]
        assert len(data) == csize, f"{name}: short read"
        if method == 8:
            data = zlib.decompress(data, -15)
        elif method != 0:
            raise RuntimeError(f"{name}: compression method {method}")
        assert len(data) == usize and zlib.crc32(data) & 0xFFFFFFFF == crc, f"{name}: size/crc mismatch"
        out[w] = data
    return out, found


def colmap_info(sparse):
    with open(sparse / "cameras.bin", "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        cams = [struct.unpack("<iiQQ", f.read(24)) for _ in range(1)]
    with open(sparse / "images.bin", "rb") as f:
        nimg = struct.unpack("<Q", f.read(8))[0]
    model = {0: "SIMPLE_PINHOLE", 1: "PINHOLE", 2: "SIMPLE_RADIAL", 3: "RADIAL", 4: "OPENCV", 5: "OPENCV_FISHEYE"}
    return {"n_cameras": n, "camera_model": model.get(cams[0][1], cams[0][1]), "camera_wh": cams[0][2:4],
            "n_registered": nimg}


def png_wh(p):
    with open(p, "rb") as f:
        h = f.read(24)
    return struct.unpack(">II", h[16:24])


def do_scene(h, args):
    root = args.out / h
    gs = root / "gaussian_splat"
    if (root / "DONE").exists():
        return h, "skip", None
    t0 = time.time()
    st = {"hash": h, "batch": args.batch}
    gs.mkdir(parents=True, exist_ok=True)
    # 1. images + poses
    if not (gs / "transforms.json").exists() or not (root / "IMAGES_OK").exists():
        z = args.out / "_tmp" / f"{h}.zip"
        hub_file(HF.format(repo="DL3DV-ALL-960P", batch=args.batch, hash=h), lambda u: curl(u, out=z))
        st["zip_bytes"] = z.stat().st_size
        with zipfile.ZipFile(z) as zf:
            for m in zf.infolist():
                rel = m.filename.split("/", 1)[1] if "/" in m.filename else m.filename
                if not rel or m.is_dir():
                    continue
                dst = gs / rel
                dst.parent.mkdir(parents=True, exist_ok=True)
                with zf.open(m) as src, open(dst, "wb") as f:
                    shutil.copyfileobj(src, f, 1 << 22)
        z.unlink()
        (root / "IMAGES_OK").touch()
    # 2. COLMAP sparse model
    sp = gs / "sparse" / "0"
    if not all((sp / s).exists() for s in SPARSE):
        want = tuple(f"colmap/sparse/0/{s}" for s in SPARSE)
        data, found = hub_file(HF.format(repo="DL3DV-ALL-ColmapCache", batch=args.batch, hash=h),
                               lambda u: zip_members_remote(u, want))
        missing = [w for w in want if w not in data]
        if missing:
            raise RuntimeError(f"colmap cache lacks {missing}")
        sp.mkdir(parents=True, exist_ok=True)
        for w, b in data.items():
            (sp / w.rsplit("/", 1)[1]).write_bytes(b)
    # 3. checks
    tf = json.load(open(gs / "transforms.json"))
    pngs = sorted((gs / "images_4").glob("*.png"))
    wh = {png_wh(p) for p in pngs}
    st.update(n_frames=len(tf["frames"]), n_png=len(pngs), png_sizes=sorted(wh),
              tf_camera_model=tf.get("camera_model"), tf_wh=(tf.get("w"), tf.get("h")),
              distortion={k: tf.get(k) for k in ("k1", "k2", "p1", "p2") if k in tf},
              **colmap_info(sp), seconds=round(time.time() - t0, 1))
    tf_names = {os.path.basename(fr["file_path"]) for fr in tf["frames"]}
    st["frames_missing_png"] = len(tf_names - {p.name for p in pngs})
    st["extra_png"] = st["n_png"] - (st["n_frames"] - st["frames_missing_png"])  # PNGs not in transforms.json (harmless)
    ok = (st["frames_missing_png"] == 0 and wh == {(960, 540)}
          and st["n_registered"] > 0)
    st["ok"] = ok
    json.dump(st, open(root / "status.json", "w"), indent=1)
    if ok:
        (root / "DONE").touch()
    return h, "ok" if ok else "CHECK", st


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--batch", default="1K")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0, help="only the first N scenes (smoke test)")
    args = ap.parse_args()
    (args.out / "_tmp").mkdir(parents=True, exist_ok=True)
    meta = args.out / "meta" / "DL3DV-valid.csv"
    if not meta.exists():
        meta.parent.mkdir(parents=True, exist_ok=True)
        curl(META, out=meta)
    rows = [r for r in csv.DictReader(open(meta)) if r["batch"] == args.batch]
    bench = {p.name for p in BENCH_DIR.iterdir() if len(p.name) == 64}
    scenes = sorted(r["hash"] for r in rows if r["hash"] not in bench)
    excluded = sorted(r["hash"] for r in rows if r["hash"] in bench)
    (args.out / "meta" / f"scenes_{args.batch}.txt").write_text("\n".join(scenes) + "\n")
    (args.out / "meta" / f"excluded_benchmark_{args.batch}.txt").write_text("\n".join(excluded) + "\n")
    if args.limit:
        scenes = scenes[:args.limit]
    print(f"batch {args.batch}: {len(rows)} scenes, {len(excluded)} benchmark excluded, {len(scenes)} to do", flush=True)
    t0, n_ok, n_bad = time.time(), 0, 0
    with ThreadPoolExecutor(args.workers) as ex:
        futs = {ex.submit(do_scene, h, args): h for h in scenes}
        for k, f in enumerate(as_completed(futs), 1):
            h = futs[f]
            try:
                _, res, st = f.result()
            except Exception as e:
                res, st = "FAIL", None
                (args.out / h).mkdir(parents=True, exist_ok=True)
                (args.out / h / "error.txt").write_text(traceback.format_exc())
                print(f"FAIL {h}: {e}", flush=True)
            n_ok += res in ("ok", "skip")
            n_bad += res not in ("ok", "skip")
            if res == "CHECK":
                print(f"CHECK {h}: {json.dumps(st)}", flush=True)
            if k % 10 == 0 or k == len(scenes):
                el = time.time() - t0
                print(f"[{k}/{len(scenes)}] ok {n_ok} bad {n_bad}, {el / 60:.1f} min, "
                      f"eta {el / k * (len(scenes) - k) / 60:.0f} min", flush=True)
    print(f"finished: ok {n_ok}, bad {n_bad}", flush=True)
    sys.exit(1 if n_bad else 0)


if __name__ == "__main__":
    main()
