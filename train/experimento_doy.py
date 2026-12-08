"""Comparación controlada: misma fase A y coste, con/sin seno/coseno del día del año.

Ejecutar con GPU propia: python train/experimento_doy.py --output data/experimentos/doy_v1
No usa ni fine-tunea el checkpoint final (que vio junio): evitar fuga temporal.
"""

import argparse
import copy
import json
import math
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy.ndimage import gaussian_filter, uniform_filter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "app"))
from gfs_forecast import make_windows  # noqa: E402
from modelo import Net  # noqa: E402

DENOM = np.array([25.360, 2.0652, 2.6776, 2.0876])  # overview oficial RH,T,U,V
NAMES = ("RH", "T", "U", "V")


def evaluate(pred, target, times, dem):
    def group(mask):
        e = pred[mask].astype(np.float64) - target[mask].astype(np.float64)
        rmse = np.sqrt(np.mean(e * e, axis=(0, 1, 2)))
        return {"n_horas": int(mask.sum()), "rmse": dict(zip(NAMES, rmse.tolist())),
                "score_overview": float(1 - np.mean(rmse / DENOM))}

    official = np.array([int(t[-2:]) % 3 == 0 for t in times])
    if not official.any():
        raise ValueError("Sin horas oficiales 00,03,...,21 UTC")
    result = {"oficial_3h": group(official), "por_hora_utc": {}, "por_altura_m": {}}
    for hour in range(0, 24, 3):
        mask = np.array([int(t[-2:]) == hour for t in times])
        if mask.any():
            result["por_hora_utc"][f"{hour:02d}"] = group(mask)
    for lo, hi in ((0, 1000), (1000, 2500), (2500, 3500), (3500, 4500), (4500, 6000)):
        cells = (dem >= lo) & (dem < hi)
        if cells.any():
            e = pred[official][:, cells].astype(np.float64) - target[official][:, cells].astype(np.float64)
            rmse = np.sqrt(np.mean(e * e, axis=(0, 1)))
            result["por_altura_m"][f"{lo}-{hi}"] = {
                "n_celdas": int(cells.sum()), "rmse": dict(zip(NAMES, rmse.tolist())),
                "score_overview": float(1 - np.mean(rmse / DENOM))}
    return result


def run(args):
    if args.output.exists():
        raise ValueError("Directorio existente: no sobrescribir resultados de otro ensayo")
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    with np.load(args.data_dir / "train.npz", allow_pickle=False) as d:
        x, y, times = d["X"], d["Y"], d["times"].astype(str)
    with np.load(args.data_dir / "static.npz", allow_pickle=False) as d:
        st = dict(d)
    split = "2024061600"
    train_idx = np.flatnonzero(times < split)
    val_idx = np.flatnonzero(times >= split)
    if not len(train_idx) or not len(val_idx) or times[-1] != "2024063023":
        raise ValueError("Split o datos oficiales inesperados; revisar antes de entrenar")
    if args.limit:
        train_idx = train_idx[-args.limit:]
    hours = np.array([int(t[-2:]) for t in times], np.int64)
    doy = np.array([datetime.strptime(t, "%Y%m%d%H").timetuple().tm_yday - 1 for t in times])
    windows, _ = make_windows(x, times)
    def tensor(v):
        return torch.as_tensor(np.asarray(v), dtype=torch.float32, device=dev)
    cfg = dict(width=96, dil=(1, 2, 4, 8, 1, 2, 4, 8), base="gfs", use_clim=1,
               rh_phys=1, bs=32, lr=1e-3, ema=0.995, seeds=[0, 1, 2])
    dem = st["dem"]
    lat, lon = np.meshgrid(st["wrf_lats"], st["wrf_lons"], indexing="ij")
    grid = tensor(np.stack([(lon - st["gfs_lons"][0]) / (st["gfs_lons"][-1] - st["gfs_lons"][0]) * 2 - 1,
                            (lat - st["gfs_lats"][0]) / (st["gfs_lats"][-1] - st["gfs_lats"][0]) * 2 - 1], -1)[None])
    dn = (dem - dem.mean()) / dem.std()
    g0, g1 = np.gradient(dn)
    g0, g1 = g0 / g0.std(), g1 / g1.std()
    stat = [dn, (dem - gaussian_filter(dem, 3)) / (dem - gaussian_filter(dem, 3)).std(), g0, g1]
    for radius in (1, 8):
        rel = dem - gaussian_filter(dem, radius)
        stat.append(rel / rel.std())
    dd = dem - uniform_filter(dem, size=9, mode="nearest")
    dd = tensor(dd - dd.mean())
    w, yy = tensor(windows), tensor(y)
    h = torch.as_tensor(hours, dtype=torch.long, device=dev)
    days = tensor(doy)
    tensors = dict(GRID=grid, STAT=tensor(np.stack(stat))[None], G0=tensor(g0)[None, None],
                   G1=tensor(g1)[None, None], DD=dd)
    def interp(v):
        return F.grid_sample(v.permute(0, 3, 1, 2), grid.expand(len(v), -1, -1, -1),
                             align_corners=True, padding_mode="border").permute(0, 2, 3, 1)
    with torch.no_grad():
        tensors["MU"] = tensor(x[train_idx].mean((0, 1, 2)))
        tensors["SD"] = tensor(x[train_idx].std((0, 1, 2)))
        clim = np.stack([y[train_idx[hours[train_idx] == k]].mean(0) for k in range(24)])
        tensors["CLIM"] = tensor(clim)
        tensors["ASD"] = tensor((y[train_idx] - clim[hours[train_idx]]).std((0, 1, 2)))
        tensors["YMU"] = tensor(y[train_idx].mean((0, 1, 2)))
        tensors["YSD"] = tensor(y[train_idx].std((0, 1, 2)))
        # Misma preparación de la fase A original: regresión vertical por hora.
        residual = torch.cat([yy[b] - interp(w[b, 2]) for b in np.array_split(train_idx, math.ceil(len(train_idx) / 128))])
        lapse = torch.stack([((v - v.mean()) * dd).sum() / dd.square().sum()
                             for v in (residual[hours[train_idx] == k, ..., 1].mean(0) for k in range(24))])
        tensors["LAPSE"] = lapse
        # El original aplica corrección física RH solo al calcular RSD, no en phys() de inferencia.
        rsd = []
        for b in np.array_split(train_idx, math.ceil(len(train_idx) / 128)):
            base = interp(w[b, 2]).clone()
            tc = base[..., 1] + lapse[h[b]][:, None, None] * dd
            def es(temp):
                c = temp - 273.15
                return 6.112 * torch.exp(17.62 * c / (243.12 + c))
            base[..., 0] = (base[..., 0] * es(base[..., 1]) / es(tc)).clamp(0, 100)
            base[..., 1] = tc
            rsd.append(yy[b] - base)
        tensors["RSD"] = torch.cat(rsd).std((0, 1, 2))
        del rsd, residual

    def physical(model, b):
        anomaly = model(w[b], h[b], days[b] if model.cfg.get("doy") else None)
        base = interp(w[b, 2]).clone()
        base[..., 1] += lapse[h[b]][:, None, None] * dd
        return base + anomaly * tensors["RSD"]

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.mkdir()
    metadata = {"split_utc": split, "val_final": str(times[-1]), "train_hours": int(len(train_idx)),
                "val_hours": int(len(val_idx)), "epochs": args.epochs, "seeds": args.seeds,
                "device": str(dev), "diagnostic_only": bool(args.limit or args.epochs != 16 or args.seeds != [0, 1, 2]),
                "denom_overview_RH_T_U_V": DENOM.tolist()}
    (args.output / "config.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    for use_doy in (False, True):
        label = "doy" if use_doy else "baseline"
        cfg_run = dict(cfg, doy=use_doy, epochs=args.epochs, seeds=args.seeds)
        models = []
        for seed in args.seeds:
            torch.manual_seed(seed)
            rng = np.random.default_rng(seed)
            model = Net(cfg_run, tensors).to(dev)
            torch.nn.init.zeros_(model.out.weight)
            torch.nn.init.zeros_(model.out.bias)
            ema = copy.deepcopy(model)
            optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=1e-4)
            scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=cfg["lr"],
                        total_steps=args.epochs * math.ceil(len(train_idx) / cfg["bs"]), pct_start=.15)
            for epoch in range(args.epochs):
                order = rng.permutation(train_idx)
                started = time.monotonic()
                model.train()
                for begin in range(0, len(order), cfg["bs"]):
                    b = order[begin:begin + cfg["bs"]]
                    pred = physical(model, b)
                    loss = torch.sqrt((((pred - yy[b]) / tensors["ASD"]) ** 2).mean((0, 1, 2)) + 1e-6).mean()
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
                    optimizer.step()
                    scheduler.step()
                    with torch.no_grad():
                        for pe, pm in zip(ema.parameters(), model.parameters()):
                            pe.mul_(cfg["ema"]).add_(pm, alpha=1-cfg["ema"])
                print(label, seed, epoch + 1, f"{time.monotonic()-started:.0f}s", flush=True)
            models.append(ema.eval().cpu())
        # Guardar exactamente las estadísticas de train y los estados; datos y predicciones quedan locales.
        saved = {k: v.cpu() for k, v in tensors.items() if k in
                 ("MU", "SD", "CLIM", "ASD", "RSD", "YMU", "YSD", "LAPSE", "DD")}
        torch.save(dict(cfg=cfg_run, states=[m.state_dict() for m in models], **saved), args.output / f"{label}.pt")
        models = [m.to(dev) for m in models]
        with torch.inference_mode():
            predicted = torch.cat([torch.stack([physical(m, b) for m in models]).mean(0).cpu()
                                   for b in np.array_split(val_idx, math.ceil(len(val_idx) / 32))]).numpy()
        predicted[..., 0] = np.clip(predicted[..., 0], 0, 100)
        report = evaluate(predicted, y[val_idx], times[val_idx], dem)
        (args.output / f"{label}_metricas.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(label, report["oficial_3h"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data", help="directorio de train.npz y static.npz oficiales")
    parser.add_argument("--epochs", type=int, default=16)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--limit", type=int, help="solo smoke: últimas N horas del entrenamiento")
    opts = parser.parse_args()
    if opts.epochs < 1 or (opts.limit is not None and opts.limit < 32):
        parser.error("epochs>=1 y limit>=32")
    run(opts)
