"""Check capacity-run optimizer steps, saved OOF, and architecture without retraining."""
import json
import numpy as np
import torch
from model_1c_capacity import Net1CCapacity
from phase1c import VARS, data, predict, summary
from phase1c_capacity import ROOT, WIDTH


def main():
    d = data()
    preflight = json.loads((ROOT/'preflight/preflight.json').read_text())
    config = json.loads((ROOT/'uniform1/config.json').read_text())
    epochs = json.loads((ROOT/'uniform1/epochs.json').read_text())
    report = json.loads((ROOT/'uniform1/report.json').read_text())
    comparisons = json.loads((ROOT/'comparison.json').read_text())
    model = Net1CCapacity(WIDTH).cuda()
    assert sum(p.numel() for p in model.parameters()) == config['parameters'] >= 2_620_692
    assert [block.net[1].dilation[0] for block in model.high] == [1,2,4,8]
    assert model.map.shape == (1,8,70,35) and model.attn.embed_dim == 256
    assert config['sampled_rows'] == config['train_rows'] == len(d.ti) == 2599
    assert config['steps_per_epoch'] == preflight['steps'] == 163
    assert len(epochs) == config['epochs'] == 22
    assert all(row['steps'] == row['epoch']*163 and np.isfinite(row['loss']) for row in epochs)
    assert epochs[-1]['steps'] == 3586 and epochs[-1]['loss'] < epochs[0]['loss']
    assert np.array_equal(np.load(ROOT/'uniform1/VAL3_times.npy',allow_pickle=False), d.times[d.vi])
    saved = np.load(ROOT/'uniform1/VAL3.npy',allow_pickle=False)
    assert saved.shape == d.truth.shape and np.isfinite(saved).all()
    assert summary(d,saved) == report['val'] == comparisons['models']['1C_capacity_uniform1']
    assert report['peak_reserved_GiB'] < 2.5 and report['wall_seconds'] < 600
    assert np.array_equal(d.clim, np.stack([d.y[d.train & (d.h == h)].mean(0,dtype=np.float64)
                                           for h in range(24)]).astype('float32'))
    del model
    torch.cuda.empty_cache()
    states = []
    for j,var in enumerate(VARS):
        ck = torch.load(ROOT/f'uniform1/best_{var}.pt',map_location='cuda',weights_only=False)
        assert ck['variable'] == var and ck['epoch'] == report['best_epoch'][var]
        assert json.loads(json.dumps(ck['config'])) == config
        assert np.array_equal(ck['clim'],d.clim) and np.array_equal(ck['mu'],d.mu)
        model = Net1CCapacity(WIDTH).cuda()
        model.load_state_dict(ck['model'])
        assert np.array_equal(predict(model,d)[...,j],saved[...,j]), var
        states.append(ck['model']['map'].cpu())
        del model
        torch.cuda.empty_cache()
    assert torch.count_nonzero(states[0]) > 0, 'Learned static map did not update'
    assert not torch.equal(states[0],states[1]), 'Distinct best-epoch checkpoints must differ'
    print('1C capacity checks OK: 3586 minibatch optimizer steps, four checkpoint OOF reconstructions',flush=True)


if __name__ == '__main__':
    main()
