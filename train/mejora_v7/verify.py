"""Verify saved variable checkpoints reconstruct the saved OOF and old row orientation."""
import numpy as np
import torch
from run import Data, Net, OLD, OUT, VARS, metrics


def main():
    d = Data()
    for label in ('A', 'B'):
        saved = np.load(OUT / f'{label}_VAL3.npy', allow_pickle=False)
        assert saved.shape == d.truth.shape and np.isfinite(saved).all()
        for j, var in enumerate(VARS):
            # Only locally generated checkpoints at these fixed paths are trusted for pickle loading.
            checkpoint = torch.load(OUT / f'{label}_best_{var}.pt', map_location='cuda', weights_only=False)
            assert checkpoint['variable'] == var and checkpoint['seed'] == 20261203
            assert np.array_equal(checkpoint['mu'], d.mu) and np.array_equal(checkpoint['sd'], d.sd)
            model = Net(checkpoint['width']).cuda()
            model.load_state_dict(checkpoint['model'])
            from run import predict
            reconstructed = predict(model, d)[..., j]
            assert np.array_equal(reconstructed, saved[..., j]), (label, var)
            print('checkpoint matches OOF', label, var, checkpoint['epoch'])
            del model
            torch.cuda.empty_cache()
    old = np.load(OLD / 'original_A_unet96_s0.npy', allow_pickle=False)
    direct = metrics(old, d.truth, d.denom)
    reversed_rows = metrics(old, d.truth[:, ::-1], d.denom)
    print('original orientation direct/flipped score', direct['score'], reversed_rows['score'])
    assert direct['score'] > reversed_rows['score']


if __name__ == '__main__':
    main()
