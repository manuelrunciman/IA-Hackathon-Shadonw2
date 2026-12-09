"""Five frozen-epoch spectral seeds; all writes remain in this experiment."""
import copy
import gc
import importlib.util
import json
import os
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
V12 = HERE.parent
V11 = V12.parent/'v11_diurnal_convnext'
sys.path.insert(0, str(V12))
spec = importlib.util.spec_from_file_location('v12_phase1_runner', V12/'run.py')
v12 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(v12)  # Reuses v11 Dataset/forward/loss/EMA with the spectral Net.
sys.path.insert(0, str(V11))
import phaseb as source

P = v12.p
SEEDS = (42, 101, 202, 303, 404)
EPOCHS = {'RH': 12, 'T': 13, 'U': 11, 'V': 12}
CK = HERE/'checkpoints'


def cleanup():
    gc.collect()
    torch.cuda.empty_cache()


def verify_masks(d):
    stamps = d.times[d.vi].astype(str)
    assert len(stamps) == 264 and not any(t.startswith('20240731') for t in d.times)
    known = set(d.times)
    for stamp in ('2024073021', '2024080100'):
        match = np.flatnonzero(stamps == stamp)
        assert len(match) == 1
        i = int(d.vi[match[0]])
        current = datetime.strptime(stamp, '%Y%m%d%H')
        for delta, col in ((-12, 45), (-6, 51), (6, 57), (12, 63)):
            endpoint = (current+timedelta(hours=delta)).strftime('%Y%m%d%H')
            present = endpoint in known
            assert not present if (stamp == '2024073021' and delta > 0) or (stamp == '2024080100' and delta < 0) else present
            assert bool(d.feat[i, col+4, 0, 0]) == present
            if not present:
                assert not d.feat[i, col:col+4].any()
                assert not d.feat[i, col+5].any()
    return {'2024073021': 'positive offsets absent and zero',
            '2024080100': 'negative offsets absent and zero'}


def check():
    assert os.environ.get('PYTHONDONTWRITEBYTECODE') == '1' and sys.dont_write_bytecode
    assert torch.cuda.is_available() and torch.cuda.get_device_name(0).startswith('NVIDIA GeForce RTX 3050')
    report = json.loads((V12/'report.json').read_text(encoding='utf-8'))
    assert report['phaseB_allowed'] and report['chosen_epochs'] == EPOCHS
    assert v12.sha(P.ROOT/'data/train.npz') == json.loads((V12/'preflight.json').read_text())['train_sha256']
    return report


def train(d):
    assert len(d.ti) == 2935 and len(d.vi) == 264 and d.feat.shape[1] == 80
    assert CK.is_dir() and not any(CK.iterdir())
    epochs = {}
    for seed in SEEDS:
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        np.random.seed(seed)
        torch.backends.cudnn.benchmark = False
        torch.cuda.reset_peak_memory_stats()
        net = v12.Net().cuda()
        ema = copy.deepcopy(net).eval()
        opt = torch.optim.AdamW(net.parameters(), lr=.001, weight_decay=.01)
        steps = (len(d.ti)+P.BATCH-1)//P.BATCH
        scheduler = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=.001, total_steps=22*steps)
        scaler = torch.amp.GradScaler('cuda')
        assert steps == 184 and scheduler.total_steps == 4048
        rng = np.random.default_rng(seed)
        log = []
        started = time.monotonic()
        step = 0
        for epoch in range(1, 14):
            clock = time.monotonic()
            step, loss, peak = P.epoch(net, ema, opt, scheduler, scaler, d, rng, step)
            assert step == epoch*steps and np.isfinite(loss) and peak < 2.0
            for var in P.VARS:
                if EPOCHS[var] == epoch:
                    path = CK/f'seed_{seed}_{var}.pt'
                    assert not path.exists()
                    torch.save(dict(model=ema.state_dict(), epoch=epoch, seed=seed, variable=var,
                                    total_steps=scheduler.total_steps, steps_per_epoch=steps,
                                    train_sha256=v12.sha(P.ROOT/'data/train.npz')),
                               path)
            row = {'epoch':epoch,'steps':step,'loss':loss,'peak_reserved_GiB':peak,
                   'seconds':time.monotonic()-clock}
            log.append(row)
            (HERE/f'seed_{seed}_epochs.json').write_text(json.dumps(log, indent=2),encoding='utf-8')
            print('TRAIN',seed,epoch,step,loss,peak,flush=True)
        assert step == 13*184
        epochs[str(seed)] = {'seconds':time.monotonic()-started, 'peak_reserved_GiB':max(r['peak_reserved_GiB'] for r in log)}
        del net,ema,opt,scheduler,scaler
        cleanup()
    (HERE/'training_report.json').write_text(json.dumps(epochs, indent=2),encoding='utf-8')


def infer(d, sample):
    assert not (HERE/'pred_v12_5seeds_solo.npz').exists() and not (HERE/'pred_v12_5seeds_solo.csv').exists()
    table = np.empty((len(d.vi),70,35,5,4),np.float32)
    manifest = {}
    for i, seed in enumerate(SEEDS):
        assert len(json.loads((HERE/f'seed_{seed}_epochs.json').read_text())) == 13
        for j,var in enumerate(P.VARS):
            path = CK/f'seed_{seed}_{var}.pt'
            ck = torch.load(path,map_location='cpu',weights_only=True)
            assert (ck['seed'],ck['epoch'],ck['variable'],ck['steps_per_epoch'],ck['total_steps'],ck['train_sha256']) == (
                seed,EPOCHS[var],var,184,4048,v12.sha(P.ROOT/'data/train.npz'))
            net = v12.Net().cuda().eval()
            net.load_state_dict(ck['model'],strict=True)
            table[...,i,j] = P.predict(net,d)[...,j]
            manifest[f'{seed}_{var}'] = {'path':str(path.relative_to(P.ROOT)).replace('\\','/'),'sha256':v12.sha(path)}
            del net,ck
            cleanup()
    assert np.isfinite(table).all() and len(manifest)==20
    prediction = table.astype('float64').mean(axis=3).astype('float32')
    assert prediction.shape==(264,70,35,4) and np.isfinite(prediction).all()
    np.savez(HERE/'pred_v12_5seeds_solo.npz',predictions=prediction,times=d.times[d.vi])
    import pandas as pd
    frame = pd.DataFrame(prediction.reshape(-1,4),columns=P.VARS)
    frame.insert(0,'id',sample.id)
    frame.to_csv(HERE/'pred_v12_5seeds_solo.csv',index=False,float_format='%.3f')
    (HERE/'manifest.json').write_text(json.dumps({'checkpoints':manifest,
        'npz_sha256':v12.sha(HERE/'pred_v12_5seeds_solo.npz'),
        'csv_sha256':v12.sha(HERE/'pred_v12_5seeds_solo.csv'),
        'dispersion_mean':table.std(axis=3).mean(axis=(0,1,2)).tolist()},indent=2),encoding='utf-8')
    print('INFER',HERE/'pred_v12_5seeds_solo.npz',flush=True)


def main():
    check()
    stage=sys.argv[1] if len(sys.argv)==2 else None
    assert stage in ('train','infer')
    d,sample=source.data()
    masks=verify_masks(d)
    (HERE/'mask_report.json').write_text(json.dumps(masks,indent=2),encoding='utf-8')
    if stage=='train':
        train(d)
    else:
        assert (HERE/'training_report.json').exists()
        infer(d,sample)
    del d
    cleanup()


if __name__=='__main__':
    main()
