"""FASE 1B only: train minibatches, keep per-variable VAL3 best, compare local OOF."""
import argparse
import copy
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch

from model_1b import Net1B
from run import CUT, Data, OLD, OUT, SEED, VARS, metrics, seed_all

HERE = OUT / '1B'
EPOCHS = 22
WIDTH = 64
BATCH = 16


def setup(d):
    d.clim_gpu = torch.from_numpy(d.clim).cuda()
    d.mu_gpu = torch.from_numpy(d.mu).cuda()
    d.sd_gpu = torch.from_numpy(d.sd).cuda()
    d.denom_gpu = torch.as_tensor(d.train_denom, dtype=torch.float32, device='cuda')


def forward(model, d, ids, with_y=True):
    f, x, y, h = d.batch(ids, with_y=with_y)
    base, dynamic = d.physical(x, h)
    with torch.amp.autocast('cuda'):
        out = model(f, d.stat, d.grid, base, dynamic, h, d.clim_gpu,
                    d.mu_gpu, d.sd_gpu, d.denom_gpu)
    with torch.amp.autocast('cuda', enabled=False):
        pred = base + out.float() * d.scale
    return pred, y


@torch.no_grad()
def predict(model, d):
    model.eval()
    return np.concatenate([forward(model, d, ids, False)[0].cpu().numpy()
                           for ids in (d.vi[i:i+BATCH] for i in range(0, len(d.vi), BATCH))])


def run(d, label, dest, preflight=False):
    assert not dest.exists() or (preflight and not any(dest.iterdir())), f'Refusing to overwrite existing 1B run: {dest}'
    dest.mkdir(parents=True, exist_ok=preflight)
    seed_all()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    model = Net1B(WIDTH).cuda()
    count = sum(p.numel() for p in model.parameters())
    assert 1_500_000 <= count <= 4_000_000, count
    with torch.no_grad():
        assert np.array_equal(predict(model, d), physical_val(d)), 'Zero-head initial prediction is not base_fn'
    ema = copy.deepcopy(model).eval()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=.01)
    ids = d.ti if label == 'uniform1' else np.concatenate((d.ti, d.ti[np.isin(
        np.array([int(t[4:6]) for t in d.times[d.ti]]), (5, 6))]))
    steps = (len(ids) + BATCH - 1) // BATCH
    scheduler = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=1e-3, total_steps=steps*EPOCHS)
    scaler = torch.amp.GradScaler('cuda')
    rng = np.random.default_rng(SEED)
    config = dict(phase='1B', label=label, seed=SEED, epochs=EPOCHS, batch_size=BATCH,
                  num_workers=0, width=WIDTH, parameters=count, train_rows=len(d.ti),
                  sampled_rows=len(ids), steps_per_epoch=steps, total_steps=steps*EPOCHS,
                  optimizer='AdamW', scheduler='OneCycleLR', max_lr=.001,
                  ema='decay=min(.995, (1+step)/(10+step)); update after successful step',
                  train_denominators=d.train_denom.tolist(), val_denominators=d.denom.tolist(),
                  first_val=d.times[d.vi[0]], last_val=d.times[d.vi[-1]],
                  dataset_sha256=hashlib.sha256((Path(__file__).resolve().parents[2] / 'data/train.npz').read_bytes()).hexdigest())
    (dest / 'config.json').write_text(json.dumps(config, indent=2))
    best = np.full(4, np.inf)
    best_epochs = np.zeros(4, dtype=np.int64)
    best_pred = np.empty_like(d.truth)
    log = []
    step = 0
    start = time.monotonic()
    for epoch in range(1, (1 if preflight else EPOCHS) + 1):
        t0 = time.monotonic()
        model.train()
        order = rng.permutation(ids)
        losses = []
        for offset in range(0, len(order), BATCH):
            pred, y = forward(model, d, order[offset:offset+BATCH])
            # Do not clip RH or wind; the requested objective is the exact minibatch reduction.
            with torch.amp.autocast('cuda', enabled=False):
                loss = torch.sqrt((((pred - y) / d.denom_gpu) ** 2).mean((0, 1, 2)) + 1e-6).mean()
            if not bool(torch.isfinite(loss)):
                raise RuntimeError('Nonfinite minibatch loss')
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            old_scale = scaler.get_scale()
            scaler.step(opt)
            scaler.update()
            if scaler.get_scale() < old_scale:
                raise RuntimeError('AMP overflow: skipped optimizer update')
            scheduler.step()
            step += 1
            decay = min(.995, (1+step)/(10+step))
            with torch.no_grad():
                for p, q in zip(model.parameters(), ema.parameters()):
                    q.lerp_(p, 1-decay)
                for p, q in zip(model.buffers(), ema.buffers()):
                    q.copy_(p)
            losses.append(float(loss.detach()))
        torch.cuda.synchronize()
        seconds = time.monotonic()-t0
        allocated = torch.cuda.max_memory_allocated()/2**30
        reserved = torch.cuda.max_memory_reserved()/2**30
        row = dict(epoch=epoch, seconds=seconds, train_loss_mean=float(np.mean(losses)),
                   steps=step, lr=scheduler.get_last_lr()[0], peak_allocated_GiB=allocated,
                   peak_reserved_GiB=reserved)
        if max(allocated, reserved) >= 3.4:
            raise RuntimeError(f'VRAM cap exceeded: {row}')
        if preflight:
            row.update(parameters=count, estimated_run_minutes=seconds*EPOCHS/60)
            (dest/'preflight.json').write_text(json.dumps(row, indent=2))
            print('PREFLIGHT', json.dumps(row), flush=True)
            if row['estimated_run_minutes'] > 25:
                raise RuntimeError('Estimated clean run exceeds 25 minutes; adjust architecture before run')
            return row
        pv = predict(ema, d)
        row['val'] = metrics(pv, d.truth, d.denom)
        for j, var in enumerate(VARS):
            rmse = row['val']['rmse'][var]
            if rmse < best[j]:
                best[j], best_epochs[j] = rmse, epoch
                best_pred[..., j] = pv[..., j]
                torch.save(dict(epoch=epoch, variable=var, model=ema.state_dict(),
                                config=config, mu=d.mu, sd=d.sd, clim=d.clim,
                                scale=d.scale.cpu(), split=CUT), dest/f'best_{var}.pt')
                np.save(dest/f'OOF_{var}.npy', best_pred[..., j])
        log.append(row)
        (dest/'epochs.json').write_text(json.dumps(log, indent=2))
        if epoch == 1 or epoch % 5 == 0 or epoch == EPOCHS:
            print(label, json.dumps(row), flush=True)
    assert step == steps*EPOCHS
    np.save(dest/'VAL3.npy', best_pred)
    np.save(dest/'VAL3_times.npy', d.times[d.vi])
    report = dict(label=label, parameters=count, best_epoch=dict(zip(VARS, best_epochs.tolist())),
                  wall_seconds=time.monotonic()-start, peak_allocated_GiB=allocated,
                  peak_reserved_GiB=reserved, val=metrics(best_pred, d.truth, d.denom),
                  blocks={'00': metrics(best_pred, d.truth, d.denom, d.h[d.vi]==0),
                          '03-21': metrics(best_pred, d.truth, d.denom, d.h[d.vi]!=0)})
    (dest/'report.json').write_text(json.dumps(report, indent=2))
    print('RESULT', json.dumps(report), flush=True)
    del model, ema, opt
    torch.cuda.empty_cache()
    return report


@torch.no_grad()
def physical_val(d):
    return np.concatenate([d.physical(d.batch(ids, with_y=False)[1],
                                      d.batch(ids, with_y=False)[3])[0].cpu().numpy()
                           for ids in (d.vi[i:i+BATCH] for i in range(0, len(d.vi), BATCH))])


def compare(d, new_dir):
    config = json.loads((OLD/'config.json').read_text())
    assert config['split'] == CUT and config['hours'] == len(d.vi)
    source = Path(__file__).resolve().parents[2]/'data/kaggle_bances_v3/notebook4245203b04.ipynb'
    assert hashlib.sha256(source.read_bytes()).hexdigest() == config['original_sha256']
    assert np.array_equal(np.load(new_dir/'VAL3_times.npy', allow_pickle=False), d.times[d.vi])
    names = [f'original_{name}_s{seed}' for name, seeds in (
        ('A_unet96',(0,1)), ('A_dil128',(10,11)), ('S_noclim',(20,21)),
        ('L_ctx_long',(30,31))) for seed in seeds]
    original = np.stack([np.load(OLD/f'{name}.npy', allow_pickle=False).astype('float64') for name in names])
    assert original.shape == (8, *d.truth.shape) and np.isfinite(original).all()
    weights = np.repeat(np.asarray(config['variable_weights'], dtype='float64')/2, 2, axis=0)
    assert np.allclose(weights.sum(0), 1)
    old = np.einsum('mnhwv,mv->nhwv', original, weights)
    old[..., 0] = np.clip(old[..., 0], 0, 100)
    new = np.load(new_dir/'VAL3.npy', allow_pickle=False).astype('float64')
    assert new.shape == d.truth.shape and np.isfinite(new).all()

    def summary(x):
        return dict(overall=metrics(x, d.truth, d.denom),
                    utc00=metrics(x, d.truth, d.denom, d.h[d.vi]==0),
                    utc03_21=metrics(x, d.truth, d.denom, d.h[d.vi]!=0))

    correlations = {var: {name: float(np.corrcoef(
        (new[..., j]-d.truth[..., j]).ravel(),
        (original[i, ..., j]-d.truth[..., j]).ravel())[0, 1])
        for i, name in enumerate(names)} for j, var in enumerate(VARS)}
    result = dict(new=summary(new), historical=summary(old),
                  blends={str(w): summary((1-w)*old+w*new) for w in (.1,.2,.3)},
                  residual_correlations_conditional=correlations, original_names=names,
                  alignment='Current times and shape verified; historical source hash/config/split and original notebook ordering verified. Original .npy lack timestamp IDs, so exact historical row alignment and blends are conditional.',
                  val_denominators=d.denom.tolist())
    (new_dir/'comparison.json').write_text(json.dumps(result, indent=2))
    print('COMPARISON', json.dumps(result), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--preflight', action='store_true')
    args = parser.parse_args()
    assert torch.cuda.is_available() and torch.cuda.get_device_properties(0).total_memory < 5*2**30
    d = Data()
    setup(d)
    assert d.feat.shape[1:] == (45,17,13) and len(d.vi) == 112
    print('BASE', json.dumps(dict(val=metrics(physical_val(d), d.truth, d.denom),
                                  denom_train=d.train_denom.tolist(), denom_val=d.denom.tolist())), flush=True)
    if args.preflight:
        run(d, 'uniform1', HERE/'preflight', preflight=True)
        return
    assert (HERE/'preflight/preflight.json').exists(), 'Preflight required first'
    a = run(d, 'uniform1', HERE/'uniform1')
    compare(d, HERE/'uniform1')
    if a['val']['score'] > .375:
        b = run(d, 'may_jun_x2', HERE/'may_jun_x2')
        compare(d, HERE/'may_jun_x2')
        print('SELECTION', json.dumps(dict(uniform1=a['val'], may_jun_x2=b['val'])), flush=True)
    else:
        print('STOP: uniform1 <= 0.375; do not train may_jun_x2', flush=True)


if __name__ == '__main__':
    main()
