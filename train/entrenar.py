"""
shadonw · Entrenamiento del modelo de downscaling (GFS 27 km -> WRF 3 km) en GPU local.
Desde la raíz del repo, con la data en data/ (ver data/README.md). Salidas en salidas/. Ejemplos:
    python train/entrenar.py --fase A --variante base          # validación (mide VAL3)
    python train/entrenar.py --fase B --variante base --semillas 70 71 72 73
"""
import argparse, time
ap = argparse.ArgumentParser()
ap.add_argument("--fase", choices=["A", "B"], required=True, help="A = validar (solo trn); B = todos los datos + predicción de test")
ap.add_argument("--variante", default="base", choices=["base", "w", "r"], help="base | w (pesa horas 00,03..21) | r (mayo-junio x2)")
ap.add_argument("--semillas", type=int, nargs="+", default=[70])
ap.add_argument("--epocas", type=int, default=13)
ap.add_argument("--wd", type=float, default=1e-2)
ARGS = ap.parse_args()
HW, RW = {"base": (1.0, 1.0), "w": (0.3, 1.0), "r": (1.0, 2.0)}[ARGS.variante]
TAG = f"{ARGS.variante}_ep{ARGS.epocas}"
T_INICIO = time.time()
import glob, os, time
import numpy as np
import pandas as pd
import torch, torch.nn as nn, torch.nn.functional as F

def find(name):
    # Kaggle primero; en local busca en data/ del repo (corriendo desde train/ o desde la raíz)
    hits = (glob.glob(f'/kaggle/input/**/{name}', recursive=True)
            + glob.glob(f'../data/**/{name}', recursive=True)
            + glob.glob(f'data/**/{name}', recursive=True))
    assert hits, f'No encuentro {name}: descárgalo de Kaggle y ponlo en data/ (ver data/README.md)'
    return hits[0]

# carpeta de pesos: models/ del repo si existe; en Kaggle, el directorio de trabajo
MODELS_DIR = next((d for d in ('../models', 'models') if os.path.isdir(d)), '.')

tr = np.load(find('train.npz'))
te = np.load(find('test.npz'))
st = np.load(find('static.npz'))

Xtr, Ytr, ttr = tr['X'], tr['Y'], tr['times'].astype(str)
Xte, tte = te['X'], te['times'].astype(str)
dem = st['dem']
VARS = ['RH', 'T', 'U', 'V']; UNITS = ['%', 'K', 'm/s', 'm/s']

print('Train  X (GFS):', Xtr.shape, ' Y (WRF):', Ytr.shape, ' horas:', ttr[0], '→', ttr[-1])
print('Test   X (GFS):', Xte.shape, ' horas:', tte[0], '→', tte[-1])
print('DEM:', dem.shape, f'{dem.min():.0f}–{dem.max():.0f} m')

hour = lambda t: np.array([int(k[-2:]) for k in t])
val = ttr >= '2024061600'
trn = ~val

def climatology(Y, t):
    h = hour(t)
    return np.stack([Y[h == k].mean(0) for k in range(24)])   # (24, 70, 35, 4)

clim_trn = climatology(Ytr[trn], ttr[trn])
clim_rmse_val = np.sqrt(((clim_trn[hour(ttr[val])] - Ytr[val]) ** 2).mean(axis=(0, 1, 2)))

def local_score(pred, true):
    rmse = np.sqrt(((pred - true) ** 2).mean(axis=(0, 1, 2)))
    return 1 - (rmse / clim_rmse_val).mean(), dict(zip(VARS, rmse.round(3)))

print('Baseline 1 · climatología:', local_score(clim_trn[hour(ttr[val])], Ytr[val]))

# Ventana de horas GFS que entra al modelo. Gracia (0.49423): [2, 1, 0] = t-2, t-1, t.
# E1 (horas futuras): [2, 1, 0, -1, -2]. Cambiar SOLO esta línea para probarlo.
LAGS = [2, 1, 0]
T0 = LAGS.index(0)   # posición de la hora t dentro de la ventana

def windows(X, t):
    ts = pd.to_datetime(t, format='%Y%m%d%H')
    pos = {k: i for i, k in enumerate(ts)}
    out = np.empty((len(X), len(LAGS)) + X.shape[1:], np.float32)
    for i, k in enumerate(ts):
        prev = i
        for j, lag in enumerate(LAGS):
            idx = pos.get(k - pd.Timedelta(hours=lag), None)
            out[i, j] = X[idx] if idx is not None else X[i]
    return out   # (n, len(LAGS), 17, 13, 4)

Wtr, Wte = windows(Xtr, ttr), windows(Xte, tte)
print(Wtr.shape, Wte.shape)

import copy, math
from scipy.ndimage import gaussian_filter, uniform_filter

QUICK = os.environ.get('QUICK') == '1'
GPU = torch.cuda.is_available()
CFG = dict(width=96, dil=(1, 2, 4, 8, 1, 2, 4, 8),
           epochs=2 if QUICK else ARGS.epocas, bs=32, lr=1e-3,
           base='gfs', use_clim=1, rh_phys=1,
           seeds=[0] if QUICK else [0, 1, 2], ema=0.995)
print('GPU' if GPU else 'CPU', CFG)
dev = 'cuda' if GPU else 'cpu'
def to_t(a): return torch.tensor(np.asarray(a), dtype=torch.float32, device=dev)

# geometría: igual que el starter
glat, glon = st['gfs_lats'], st['gfs_lons']
wlat, wlon = st['wrf_lats'], st['wrf_lons']
LAT, LON = np.meshgrid(wlat, wlon, indexing='ij')
gy = (LAT - glat[0]) / (glat[-1] - glat[0]) * 2 - 1
gx = (LON - glon[0]) / (glon[-1] - glon[0]) * 2 - 1
GRID = to_t(np.stack([gx, gy], -1)[None])                      # (1,70,35,2)

# features estáticas del relieve
dn = (dem - dem.mean()) / dem.std()
rel = dem - gaussian_filter(dem, 3); rel = rel / rel.std()     # valle vs cresta
g0, g1 = np.gradient(dn); g0 = g0 / g0.std(); g1 = g1 / g1.std()
rel1 = dem - gaussian_filter(dem, 1); rel1 = rel1 / rel1.std() # relieve fino
rel8 = dem - gaussian_filter(dem, 8); rel8 = rel8 / rel8.std() # relieve de gran escala
STAT = to_t(np.stack([dn, rel, g0, g1, rel1, rel8]))[None]     # (1,6,70,35)
G0, G1 = to_t(g0)[None, None], to_t(g1)[None, None]            # pendiente (norte, este)
# metros sobre/bajo la altura promedio de su celda GFS de ~27 km
DEM_ANOM = dem - uniform_filter(dem, size=9, mode='nearest')
DD = to_t(DEM_ANOM - DEM_ANOM.mean())                          # (70,35)

# datos completos en el dispositivo
WTR, WTE = to_t(Wtr), to_t(Wte)
YTR = to_t(Ytr)
HTR = torch.tensor(hour(ttr), dtype=torch.long, device=dev)
HTE = torch.tensor(hour(tte), dtype=torch.long, device=dev)
VAL_IDX = torch.as_tensor(np.where(val)[0], device=dev)
ALL = np.ones(len(ttr), bool)

def interp(x):                       # (B,17,13,4) físico -> (B,70,35,4) bilineal
    f = x.permute(0, 3, 1, 2)
    f = F.grid_sample(f, GRID.expand(x.shape[0], -1, -1, -1), mode='bilinear',
                      align_corners=True, padding_mode='border')
    return f.permute(0, 2, 3, 1)

def es(Tk):                          # presión de vapor de saturación (Magnus), Tk en kelvin
    Tc = Tk - 273.15
    return 6.112 * torch.exp(17.62 * Tc / (243.12 + Tc))

def base_fn(w, h):                   # GFS interpolado + corrección por altura (+ RH física)
    b = interp(w[:, T0]).clone()
    t0 = b[..., 1]
    tc = t0 + LAPSE[h][:, None, None] * DD
    if CFG.get('rh_phys', 0):        # misma humedad absoluta, temperatura corregida por altura
        b[..., 0] = (b[..., 0] * es(t0) / es(tc)).clamp(0, 100)
    b[..., 1] = tc
    return b

def prepare(mask):
    """Calcula normalizaciones y climatología SOLO con las horas de `mask`."""
    global MU, SD, CLIM, ASD, RSD, YMU, YSD, LAPSE
    Xm = Xtr[mask]
    MU, SD = to_t(Xm.mean((0, 1, 2))), to_t(Xm.std((0, 1, 2)))
    clim = climatology(Ytr[mask], ttr[mask]); CLIM = to_t(clim)
    ASD = to_t((Ytr[mask] - clim[hour(ttr[mask])]).std((0, 1, 2)))
    YMU, YSD = to_t(Ytr[mask].mean((0, 1, 2))), to_t(Ytr[mask].std((0, 1, 2)))
    idx, res = np.where(mask)[0], []
    with torch.no_grad():
        for s in range(0, len(idx), 256):
            b = torch.as_tensor(idx[s:s+256], device=dev)
            res.append(YTR[b] - interp(WTR[b, T0]))
    R = torch.cat(res)                                   # residuo vs GFS (n,70,35,4)
    hs = HTR[torch.as_tensor(idx, device=dev)]
    # gradiente vertical de T aprendido de los datos, por hora UTC (K por metro)
    LAPSE = torch.zeros(24, device=dev)
    for k in range(24):
        rk = R[hs == k][..., 1].mean(0)
        LAPSE[k] = ((rk - rk.mean()) * DD).sum() / (DD * DD).sum()
    del R
    res = []
    with torch.no_grad():
        for s in range(0, len(idx), 256):
            bb = torch.as_tensor(idx[s:s+256], device=dev)
            res.append(YTR[bb] - base_fn(WTR[bb], HTR[bb]))
    RSD = torch.cat(res).std((0, 1, 2))

class Block(nn.Module):
    def __init__(s, w, d):
        super().__init__()
        s.n1 = nn.GroupNorm(8, w); s.c1 = nn.Conv2d(w, w, 3, padding=d, dilation=d)
        s.n2 = nn.GroupNorm(8, w); s.c2 = nn.Conv2d(w, w, 3, padding=1)
    def forward(s, x):
        return x + s.c2(F.gelu(s.n2(s.c1(F.gelu(s.n1(x))))))

class Net(nn.Module):
    def __init__(s, w=64):
        super().__init__()
        s.enc = nn.Sequential(nn.Conv2d(4 * len(LAGS) + 2, w, 3, padding=1), nn.GELU(),
                              nn.Conv2d(w, w, 3, padding=1), nn.GELU())
        s.static = nn.Parameter(torch.zeros(1, 8, 70, 35))
        s.head = nn.Conv2d(w + 26, w, 3, padding=1)
        s.blocks = nn.Sequential(*[Block(w, d) for d in CFG['dil']])
        s.out = nn.Conv2d(w, 4, 1)
        nn.init.zeros_(s.out.weight); nn.init.zeros_(s.out.bias)   # arranca en la base
    def forward(s, w, h):                       # w físico (B,3,17,13,4), h long (B,)
        B = w.shape[0]
        x = ((w - MU) / SD).permute(0, 1, 4, 2, 3).reshape(B, 4 * len(LAGS), 17, 13)
        ang = 2 * math.pi * h.float() / 24
        hh = torch.stack([ang.sin(), ang.cos()], 1)[..., None, None]
        f = s.enc(torch.cat([x, hh.expand(B, 2, 17, 13)], 1))
        f = F.grid_sample(f, GRID.expand(B, -1, -1, -1), align_corners=True)
        ig = ((interp(w[:, T0]) - YMU) / YSD).permute(0, 3, 1, 2)
        cl = ((CLIM[h] - YMU) / YSD).permute(0, 3, 1, 2) * CFG.get('use_clim', 1)
        iw = interp(w[:, T0])[..., 2:4].permute(0, 3, 1, 2)          # viento GFS (U,V) en 3 km
        up = (iw[:, :1] * G1 + iw[:, 1:] * G0) / 3                  # componente que sube/baja la ladera
        cr = (-iw[:, :1] * G0 + iw[:, 1:] * G1) / 3                 # componente transversal
        z = torch.cat([f, STAT.expand(B, -1, -1, -1), cl, ig, up, cr,
                       s.static.expand(B, -1, -1, -1), hh.expand(B, 2, 70, 35)], 1)
        return s.out(s.blocks(s.head(z))).permute(0, 2, 3, 1)


# --- E5: métrica de Kaggle (solo horas 00,03,...,21 UTC) y pesos en la pérdida ---
H3 = hour(ttr[val]) % 3 == 0
clim_rmse_val3 = np.sqrt(((clim_trn[hour(ttr[val])][H3] - Ytr[val][H3]) ** 2).mean(axis=(0, 1, 2)))
def local_score3(pred, true):
    rmse = np.sqrt(((pred[H3] - true[H3]) ** 2).mean(axis=(0, 1, 2)))
    return 1 - (rmse / clim_rmse_val3).mean(), dict(zip(VARS, rmse.round(3)))
MON = pd.to_datetime(ttr, format='%Y%m%d%H').month.values
WROW = np.where(hour(ttr) % 3 == 0, 1.0, HW) * np.where(MON >= 5, RW, 1.0)
WROW_T = torch.tensor(WROW, dtype=torch.float32, device=dev)
print('E5', TAG, 'HW', HW, 'RW', RW, 'clim3', clim_rmse_val3.round(3))

def phys(model, w, h):                          # predicción en unidades físicas
    out = model(w, h)
    if CFG['base'] == 'gfs':
        base = interp(w[:, T0])
        corr = torch.zeros_like(base); corr[..., 1] = LAPSE[h][:, None, None] * DD
        return base + corr + out * RSD
    return CLIM[h] + out * ASD

@torch.no_grad()
def predict(models, W, H, bs=128):
    out = []
    for s in range(0, len(W), bs):
        out.append(torch.stack([phys(m.eval(), W[s:s+bs], H[s:s+bs]) for m in models]).mean(0).cpu())
    P = torch.cat(out).numpy()
    P[..., 0] = np.clip(P[..., 0], 0, 100)      # la humedad relativa está entre 0 y 100
    return P

def train(seed, mask, epochs, validate=True):
    torch.manual_seed(seed); np.random.seed(seed)
    bs = CFG['bs']
    model = Net(CFG['width']).to(dev); ema = copy.deepcopy(model)
    idx = np.where(mask)[0]
    opt = torch.optim.AdamW(model.parameters(), lr=CFG['lr'], weight_decay=ARGS.wd)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=CFG['lr'], total_steps=epochs * math.ceil(len(idx) / bs), pct_start=0.15)
    for ep in range(epochs):
        model.train(); np.random.shuffle(idx); t0 = time.time()
        for s in range(0, len(idx), bs):
            b = torch.as_tensor(idx[s:s+bs], device=dev)
            p = phys(model, WTR[b], HTR[b])
            # pérdida = la métrica: promedio de RMSE/RMSE_clim por variable
            wb = WROW_T[b][:, None, None, None]
            loss = torch.sqrt(((((p - YTR[b]) / ASD) ** 2) * wb).mean((0, 1, 2)) / wb.mean() + 1e-6).mean()
            opt.zero_grad(set_to_none=True); loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step()
            with torch.no_grad():
                for pe, pm in zip(ema.parameters(), model.parameters()):
                    pe.mul_(CFG['ema']).add_(pm, alpha=1 - CFG['ema'])
        if validate:
            Pv = predict([ema], WTR[VAL_IDX], HTR[VAL_IDX]); sc, pv = local_score(Pv, Ytr[val]); sc3, pv3 = local_score3(Pv, Ytr[val])
            print(f'semilla {seed} · época {ep+1:02d} · loss {loss.item():.3f} · val {sc:.4f} · VAL3 {sc3:.4f} · {pv3} · {time.time()-t0:.0f}s', flush=True)
    return ema.eval()


os.makedirs("salidas", exist_ok=True)
if ARGS.fase == "A":
    prepare(trn)
    for sd in ARGS.semillas:
        m = train(sd, trn, CFG["epochs"], validate=True)
        Pv = predict([m], WTR[VAL_IDX], HTR[VAL_IDX])
        np.save(f"salidas/pred_val_{TAG}_s{sd}.npy", Pv.astype(np.float32))
        print(">>> FINAL", TAG, "semilla", sd, "val", round(local_score(Pv, Ytr[val])[0], 4),
              "VAL3", local_score3(Pv, Ytr[val]), flush=True)
else:
    prepare(ALL)
    for sd in ARGS.semillas:
        t0 = time.time()
        m = train(sd, ALL, CFG["epochs"], validate=False)
        P = predict([m], WTE, HTE)
        np.save(f"salidas/pred_test_{TAG}_s{sd}.npy", P.astype(np.float32))
        torch.save(dict(states=[m.state_dict()], cfg=CFG, lags=LAGS, seed=sd,
                        MU=MU.cpu(), SD=SD.cpu(), CLIM=CLIM.cpu(), ASD=ASD.cpu(), RSD=RSD.cpu(),
                        YMU=YMU.cpu(), YSD=YSD.cpu(), LAPSE=LAPSE.cpu(), DD=DD.cpu()),
                   f"salidas/model_{TAG}_s{sd}.pt")
        print(f"semilla {sd} lista en {(time.time()-t0)/60:.1f} min -> salidas/", flush=True)
print(f"FIN · {(time.time()-T_INICIO)/60:.1f} min en total")
