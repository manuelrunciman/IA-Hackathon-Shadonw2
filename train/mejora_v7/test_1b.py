"""Read-only checks on locally generated FASE 1B checkpoints and VAL3 outputs."""
import json
import numpy as np
import torch

from model_1b import Net1B
from phase1b import HERE, VARS, Data, WIDTH, metrics, physical_val, predict, setup


def main():
    d = Data()
    setup(d)
    assert np.array_equal(predict(Net1B(WIDTH).cuda(), d), physical_val(d))
    saved = np.load(HERE/'uniform1/VAL3.npy', allow_pickle=False)
    assert saved.shape == d.truth.shape and np.isfinite(saved).all()
    assert np.array_equal(np.load(HERE/'uniform1/VAL3_times.npy', allow_pickle=False), d.times[d.vi])
    for j, var in enumerate(VARS):
        # These four locally generated files are trusted; NumPy metadata needs pickle allowlisting.
        ck = torch.load(HERE/f'uniform1/best_{var}.pt', map_location='cuda', weights_only=False)
        assert ck['variable'] == var and ck['config']['seed'] == 20261203
        assert np.array_equal(ck['mu'], d.mu) and np.array_equal(ck['clim'], d.clim)
        m = Net1B(ck['config']['width']).cuda()
        m.load_state_dict(ck['model'])
        assert np.array_equal(predict(m, d)[..., j], saved[..., j]), var
        assert np.array_equal(np.load(HERE/f'uniform1/OOF_{var}.npy', allow_pickle=False), saved[..., j])
        print('checkpoint reconstructs OOF', var, ck['epoch'], flush=True)
        del m
        torch.cuda.empty_cache()
    reported = json.loads((HERE/'uniform1/report.json').read_text())['val']
    assert abs(metrics(saved, d.truth, d.denom)['score'] - reported['score']) < 1e-9
    # The minibatch objective must normalize BEFORE taking the mean and sqrt.
    p = torch.tensor([[[[2., 8., -2., 4.]]]], requires_grad=True)
    y = torch.zeros_like(p)
    denom = torch.tensor([2., 4., 1., 8.])
    objective = torch.sqrt((((p-y)/denom)**2).mean((0, 1, 2))+1e-6).mean()
    assert torch.allclose(objective, torch.sqrt(torch.tensor([1., 4., 4., .25])+1e-6).mean())
    objective.backward()
    assert torch.isfinite(p.grad).all()
    print('1B checks OK', flush=True)


if __name__ == '__main__':
    main()
