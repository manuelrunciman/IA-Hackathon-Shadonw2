"""Exact full-training-set weighted RMSE gradient, one optimizer update per epoch.

Phase 1 only. Old A/B artifacts in the parent directory are minibatch surrogates;
all files produced here live under data/experimentos_mejora/exact_/.
"""
import argparse
import copy
import json
import time

import numpy as np
import torch

from run import CUT, Data, Net, OUT, SEED, VARS, comparisons, metrics, predict, seed_all

EXACT = OUT / 'exact_'


def weighted_sse(model, data, ids, weights):
    f, x, y, h = data.batch(ids)
    base, dynamic = data.physical(x, h)
    with torch.amp.autocast('cuda'):
        residual = model(f, data.stat, data.grid, base, dynamic, h)
    with torch.amp.autocast('cuda', enabled=False):
        pred = base + residual.float() * data.scale
        pred = torch.cat((pred[..., :1].clamp(0, 100), pred[..., 1:]), dim=-1)
        return ((pred - y.float()).square() * weights[:, None, None, None]).sum((0, 1, 2))


def epoch_step(model, opt, scaler, data, order, weights, denom):
    """Two passes at identical parameters; no optimizer/EMA change before both finish.

    J = sum_v sqrt(SSE_v / W) / (4 D_v), W = 2450 * sum_i weight_i.
    dJ/dSSE_v = 1 / (8 D_v sqrt(W * SSE_v)). Full-set SSE is detached.
    """
    model.train()
    batches = [order[i:i+16] for i in range(0, len(order), 16)]
    W = 2450 * float(weights[order].sum())
    sse = torch.zeros(4, device='cuda', dtype=torch.float32)
    with torch.no_grad():
        for ids in batches:
            sse.add_(weighted_sse(model, data, ids, weights[ids]))
    if not bool(torch.isfinite(sse).all()) or not bool((sse > 0).all()):
        raise RuntimeError('Nonfinite or zero global SSE; cannot differentiate RMSE')
    objective = (torch.sqrt(sse / W) / denom).mean().item()
    coefficient = (8 * denom * torch.sqrt(W * sse)).reciprocal().detach()
    opt.zero_grad(set_to_none=True)
    for ids in batches:
        batch_sse = weighted_sse(model, data, ids, weights[ids])
        scaler.scale((batch_sse * coefficient).sum()).backward()
    scaler.unscale_(opt)
    norm = torch.linalg.vector_norm(torch.stack([
        torch.linalg.vector_norm(p.grad.float()) for p in model.parameters() if p.grad is not None]))
    if not bool(torch.isfinite(norm)):
        raise RuntimeError('Nonfinite full-set gradient')
    old_scale = scaler.get_scale()
    scaler.step(opt)
    scaler.update()
    if scaler.get_scale() < old_scale:
        raise RuntimeError('GradScaler skipped global update (overflow)')
    return objective, float(norm)


def train_one(d, label, epochs, preflight=False, lr=0.005):
    seed_all()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    model = Net(32).cuda()
    if any(isinstance(m, (torch.nn.modules.batchnorm._BatchNorm, torch.nn.Dropout)) for m in model.modules()):
        raise RuntimeError('Stateful/stochastic model would invalidate the two-pass gradient')
    ema = copy.deepcopy(model).eval()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    scaler = torch.amp.GradScaler('cuda')
    rng = np.random.default_rng(SEED)
    # Unique training hours, with explicit weights instead of duplicating rows.
    weights = np.ones(len(d.x), np.float32)
    if label == 'B':
        weights[d.ti] = np.where(np.isin(np.array([int(t[4:6]) for t in d.times[d.ti]]), (5, 6)), 2, 1)
    assert np.all(weights[d.ti] >= 1) and np.all(weights[d.ti] <= 2)
    weight_gpu = torch.from_numpy(weights).cuda()
    denom = torch.as_tensor(d.train_denom, dtype=torch.float32, device='cuda')
    best = np.full(4, np.inf)
    best_epochs = np.zeros(4, dtype=np.int64)
    best_pred = np.empty_like(d.truth)
    logs = []
    started = time.monotonic()
    for epoch in range(1, epochs + 1):
        t = time.monotonic()
        order = rng.permutation(d.ti)
        objective, grad_norm = epoch_step(model, opt, scaler, d, order, weight_gpu, denom)
        with torch.no_grad():
            if epoch == 1:
                ema.load_state_dict(model.state_dict())
            else:
                for p, q in zip(model.parameters(), ema.parameters()):
                    q.lerp_(p, .005)
                for p, q in zip(model.buffers(), ema.buffers()):
                    q.copy_(p)
        torch.cuda.synchronize()
        step_seconds = time.monotonic() - t
        allocated = torch.cuda.max_memory_allocated()/2**30
        reserved = torch.cuda.max_memory_reserved()/2**30
        if max(allocated, reserved) >= 3.4:
            raise RuntimeError(f'VRAM exceeds 3.4 GiB: {allocated=:.3f}, {reserved=:.3f}')
        if preflight:
            info = dict(label=label, step_seconds=step_seconds, global_train_objective_before_step=objective,
                        gradient_norm=grad_norm, peak_allocated_GiB=allocated,
                        peak_reserved_GiB=reserved, estimated_160_steps_minutes=step_seconds*160/60)
            (EXACT / f'preflight_{label}.json').write_text(json.dumps(info, indent=2))
            print('PREFLIGHT', json.dumps(info), flush=True)
            del model, ema, opt
            torch.cuda.empty_cache()
            return info
        pv = predict(ema, d)
        report = metrics(pv, d.truth, d.denom)
        current = np.array([report['rmse'][v] for v in VARS])
        for j, var in enumerate(VARS):
            if current[j] < best[j]:
                best[j], best_epochs[j] = current[j], epoch
                best_pred[..., j] = pv[..., j]
                torch.save(dict(epoch=epoch, variable=var, model=ema.state_dict(), width=32,
                                seed=SEED, mu=torch.from_numpy(d.mu), sd=torch.from_numpy(d.sd),
                                scale=d.scale.cpu(), split=CUT, objective='full_weighted_train_RMSE',
                                sampler=label), EXACT / f'{label}_best_{var}.pt')
        row = dict(epoch=epoch, global_train_objective_before_step=objective,
                   step_seconds=step_seconds, elapsed_seconds=time.monotonic()-t,
                   val=report, gradient_norm=grad_norm, peak_allocated_GiB=allocated,
                   peak_reserved_GiB=reserved)
        logs.append(row)
        (EXACT / f'{label}_epochs.json').write_text(json.dumps(logs, indent=2))
        if epoch == 1 or epoch % 20 == 0 or epoch == epochs:
            print(label, json.dumps(row), flush=True)
        if time.monotonic() - started > 23*60:
            raise RuntimeError(f'{label} exceeded 23 min; kept partial epochs and checkpoints, no complete OOF')
    np.save(EXACT / f'{label}_VAL3.npy', best_pred)
    info = dict(label=label, epochs=epochs, wall_seconds=time.monotonic()-started,
                best_epoch=dict(zip(VARS, best_epochs.tolist())),
                val=metrics(best_pred, d.truth, d.denom),
                blocks={'00': metrics(best_pred, d.truth, d.denom, d.h[d.vi] == 0),
                        '03-21': metrics(best_pred, d.truth, d.denom, d.h[d.vi] != 0)},
                peak_allocated_GiB=allocated, peak_reserved_GiB=reserved)
    (EXACT / f'{label}_report.json').write_text(json.dumps(info, indent=2))
    del model, ema, opt
    torch.cuda.empty_cache()
    return info


def verify(d):
    for label in ('A', 'B'):
        saved = np.load(EXACT / f'{label}_VAL3.npy', allow_pickle=False)
        for j, var in enumerate(VARS):
            checkpoint = torch.load(EXACT / f'{label}_best_{var}.pt', weights_only=True, map_location='cuda')
            assert checkpoint['objective'] == 'full_weighted_train_RMSE'
            assert checkpoint['sampler'] == label and checkpoint['variable'] == var
            model = Net(checkpoint['width']).cuda()
            model.load_state_dict(checkpoint['model'])
            assert np.array_equal(predict(model, d)[..., j], saved[..., j]), (label, var)
            print('exact checkpoint reconstructs OOF:', label, var, checkpoint['epoch'], flush=True)
            del model
            torch.cuda.empty_cache()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--preflight', action='store_true')
    parser.add_argument('--verify', action='store_true')
    parser.add_argument('--epochs', type=int, default=160)
    parser.add_argument('--lr', type=float, default=0.005)
    args = parser.parse_args()
    assert EXACT.is_dir() and args.epochs > 0 and args.lr > 0 and torch.cuda.is_available()
    d = Data()
    print('DATA', json.dumps(dict(train=len(d.ti), val3=len(d.vi),
           denom_train=d.train_denom.tolist(), denom_val3=d.denom.tolist())), flush=True)
    if args.verify:
        verify(d)
        return
    if args.preflight:
        train_one(d, 'A', 1, True, args.lr)
        train_one(d, 'B', 1, True, args.lr)
        return
    a = train_one(d, 'A', args.epochs, lr=args.lr)
    b = train_one(d, 'B', args.epochs, lr=args.lr)
    winner = 'B' if b['val']['score'] > a['val']['score'] else 'A'
    (EXACT / 'selection.json').write_text(json.dumps(dict(winner=winner, A=a, B=b,
        warning='Variable epochs and winner selected on VAL3; score not independent holdout.'), indent=2))
    comparisons(d, winner, EXACT)
    verify(d)


if __name__ == '__main__':
    main()
