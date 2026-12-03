"""Read-only VAL3 diagnostics; historical arrays have no row IDs."""
import json
import numpy as np
import torch
from torch.nn import functional as F
from phase1b import physical_val, setup
from run import CUT, Data, OLD, OUT, ROOT, VARS, metrics


def main():
    d = Data()
    setup(d)
    with np.load(ROOT/'data/static.npz') as st:
        assert st['gfs_lats'][0] > st['gfs_lats'][-1]
        assert st['wrf_lats'][0] < st['wrf_lats'][-1]
        assert st['gfs_lons'][0] < st['gfs_lons'][-1] and st['wrf_lons'][0] < st['wrf_lons'][-1]
        assert np.all(np.diff(st['wrf_lats']) > 0) and np.all(np.diff(st['gfs_lats']) < 0)
        assert st['dem'].shape == d.y.shape[1:3]
        dem = st['dem']
    ids = d.vi
    with torch.no_grad():
        pure = np.concatenate([F.grid_sample(torch.from_numpy(d.x[part]).cuda().permute(0,3,1,2),
                            d.grid.expand(len(part),-1,-1,-1), padding_mode='border',
                            align_corners=True).permute(0,2,3,1).cpu().numpy()
                            for part in np.array_split(ids, (len(ids)+15)//16)])
        base = physical_val(d)
    assert pure.shape == base.shape == d.truth.shape
    assert np.isfinite(pure).all() and np.isfinite(base).all()
    print('GEOMETRY', json.dumps(dict(cut=CUT, val_rows=len(ids), x_row0='north',
        y_dem_row0='south', col0='west', grid_corner=d.grid[0,0,0].tolist(),
        kelvin_range=[float(d.x[...,1].min()),float(d.x[...,1].max())],
        dd_range=[float(d.dem_anom.min()),float(d.dem_anom.max())],
        formula='corrected_T_K=interp_T_K-0.0065*(dem-gaussian_filter(dem,4))',
        dem_range=[float(dem.min()),float(dem.max())])), flush=True)
    masks = {'total': np.ones(len(ids),bool), '00':d.h[ids]==0,'03-21':d.h[ids]!=0}
    print('BASE', json.dumps({name:{'n':int(mask.sum()), 'pure':metrics(pure,d.truth,d.denom,mask),
        'base':metrics(base,d.truth,d.denom,mask)} for name,mask in masks.items()}),flush=True)
    # Confirm the correction identity, temperature sign and humidity vapor-pressure units.
    assert np.allclose(base[...,1]-pure[...,1], -.0065*d.dem_anom.cpu().numpy(),atol=1e-4)
    print('T_CORRECTION', json.dumps({name:{'mean_delta_K':float((base-pure)[mask,...,1].mean()),
        'correlation_delta_with_pure_error':float(np.corrcoef((base-pure)[mask,...,1].ravel(),
                                    (pure-d.truth)[mask,...,1].ravel())[0,1])}
        for name,mask in masks.items()}),flush=True)
    config = json.loads((OLD/'config.json').read_text())
    assert config['split']==CUT and config['hours']==len(ids)
    import hashlib
    assert hashlib.sha256((ROOT/'data/kaggle_bances_v3/notebook4245203b04.ipynb').read_bytes()).hexdigest()==config['original_sha256']
    names=[f'original_{name}_s{seed}' for name,seeds in (
        ('A_unet96',(0,1)),('A_dil128',(10,11)),('S_noclim',(20,21)),
        ('L_ctx_long',(30,31))) for seed in seeds]
    original=np.stack([np.load(OLD/f'{name}.npy',allow_pickle=False).astype('float64') for name in names])
    assert original.shape==(8,*d.truth.shape) and np.isfinite(original).all()
    weights=np.repeat(np.asarray(config['variable_weights'],dtype='float64')/2,2,axis=0)
    old=np.einsum('mnhwv,mv->nhwv',original,weights)
    old[...,0]=np.clip(old[...,0],0,100)
    newdir=OUT/'1B/uniform1'
    assert np.array_equal(np.load(newdir/'VAL3_times.npy',allow_pickle=False),d.times[ids])
    new=np.load(newdir/'VAL3.npy',allow_pickle=False).astype('float64')
    assert new.shape==d.truth.shape and np.isfinite(new).all()
    correlations={v:{name:float(np.corrcoef((new[...,j]-d.truth[...,j]).ravel(),
        (original[i,...,j]-d.truth[...,j]).ravel())[0,1]) for i,name in enumerate(names)}
                  for j,v in enumerate(VARS)}
    print('HISTORICAL',json.dumps(dict(names=names, historical=metrics(old,d.truth,d.denom),
        uniform1B=metrics(new,d.truth,d.denom),correlations_conditional=correlations,
        caveat='Historical .npy have no timestamp IDs: row correspondence is conditional on source/config ordering.')),flush=True)
    # Independent per-variable/block scan: explicitly in-sample and NOT deployment weights.
    grid={}
    for block,mask in masks.items():
        grid[block]={}
        for j,var in enumerate(VARS):
            results=[]
            for w in np.arange(0,.501,.1):
                blend=(1-w)*old[mask,...,j]+w*new[mask,...,j]
                rmse=float(np.sqrt(np.mean((blend-d.truth[mask,...,j])**2)))
                results.append(dict(weight_1B=float(round(w,1)),rmse=rmse,
                                    gain_vs_old=float(np.sqrt(np.mean((old[mask,...,j]-d.truth[mask,...,j])**2))-rmse)))
            grid[block][var]=dict(scan=results, in_sample_best=min(results,key=lambda r:r['rmse']))
    print('SCAN_DIAGNOSTIC_NOT_FIXED',json.dumps(grid),flush=True)


if __name__=='__main__':
    main()
