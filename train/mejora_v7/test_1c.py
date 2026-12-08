"""Self-checks for 1C timestamp joins, checkpoints and VAL3 output."""
import json
import numpy as np
import torch
from features_1c import CHANNELS, OFFSETS, make_1c
from model_1c import Net1C
from phase1c import HERE, VARS, WIDTH, data, predict, summary


def main():
    x=np.zeros((4,17,13,4),dtype='float32')
    x[:,...,0]=np.array([10,20,30,40])[:,None,None]
    x[...,1]=280
    times=np.array(['2024061521','2024061523','2024061600','2024061606'])
    train=np.array([True,True,False,False])
    features,mu,sd=make_1c(x,times,train)
    assert features.shape==(4,CHANNELS,17,13) and OFFSETS==(-6,-3,-2,-1,0,1,2,3,6)
    # At 23 UTC, +1 exists but is post-cut and must not enter a training row.
    plus_one=OFFSETS.index(1)*6
    assert features[1,plus_one+4,0,0]==0 and features[1,plus_one,0,0]==0
    # At 00 UTC, -1 exists while -2 is genuinely missing.
    minus_one=OFFSETS.index(-1)*6
    minus_two=OFFSETS.index(-2)*6
    assert features[2,minus_one+4,0,0]==1 and features[2,minus_two+4,0,0]==0
    assert np.array_equal(mu,x[train].mean((0,1,2)))
    assert np.isfinite(features).all()
    d=data()
    assert np.array_equal(d.times[d.vi],np.load(HERE/'uniform1/VAL3_times.npy',allow_pickle=False))
    saved=np.load(HERE/'uniform1/VAL3.npy',allow_pickle=False)
    assert saved.shape==d.truth.shape and np.isfinite(saved).all()
    cfg=json.loads((HERE/'uniform1/config.json').read_text())
    report=json.loads((HERE/'uniform1/report.json').read_text())
    assert len(json.loads((HERE/'uniform1/epochs.json').read_text()))==cfg['epochs']==22
    assert abs(summary(d,saved)['total']['score']-report['val']['total']['score'])<1e-9
    for j,var in enumerate(VARS):
        ck=torch.load(HERE/f'uniform1/best_{var}.pt',map_location='cuda',weights_only=False)
        assert ck['variable']==var and ck['epoch']==report['best_epoch'][var]
        assert json.loads(json.dumps(ck['config']))==cfg and np.array_equal(ck['clim'],d.clim)
        assert np.array_equal(ck['mu'],d.mu) and np.array_equal(ck['sd'],d.sd)
        model=Net1C(WIDTH).cuda()
        model.load_state_dict(ck['model'])
        assert np.array_equal(predict(model,d)[...,j],saved[...,j]),var
        del model
        torch.cuda.empty_cache()
    p=torch.tensor([[[[2.,8.,-2.,4.]]]],requires_grad=True)
    denom=torch.tensor([2.,4.,1.,8.])
    loss=torch.sqrt(((p/denom)**2).mean((0,1,2))+1e-6).mean()
    assert torch.allclose(loss,torch.sqrt(torch.tensor([1.,4.,4.,.25])+1e-6).mean())
    loss.backward()
    assert torch.isfinite(p.grad).all()
    print('1C checks OK; no checkpoint or historical output modified',flush=True)


if __name__=='__main__':
    main()
