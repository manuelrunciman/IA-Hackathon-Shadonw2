"""FASE 1C only: minibatch training and fixed-weight VAL3 comparisons."""
import argparse
import copy
import hashlib
import json
import time
import numpy as np
import torch
from features_1c import make_1c, OFFSETS
from model_1c import Net1C
from phase1b import setup
from run import CUT, Data, OLD, OUT, ROOT, VARS, metrics

HERE=OUT/'1C'
EPOCHS=22
BATCH=16
WIDTH=24
SEED=20261204


def summary(d,p):
    return dict(total=metrics(p,d.truth,d.denom),
                utc00=metrics(p,d.truth,d.denom,d.h[d.vi]==0),
                utc03_21=metrics(p,d.truth,d.denom,d.h[d.vi]!=0))


def data():
    d=Data()
    d.feat,d.mu,d.sd=make_1c(d.x,d.times,d.train)
    setup(d)
    assert d.feat.shape[1:]==(69,17,13) and len(d.vi)==112
    return d


def forward(model,d,ids,labels=True):
    f,x,y,h=d.batch(ids,with_y=labels)
    base,dynamic=d.physical(x,h)
    with torch.amp.autocast('cuda'):
        out=model(f,d.stat,d.grid,base,dynamic,h,d.clim_gpu,d.mu_gpu,d.sd_gpu,d.denom_gpu)
    with torch.amp.autocast('cuda',enabled=False):
        pred=base+out.float()*d.scale
    return pred,y


@torch.no_grad()
def predict(model,d):
    model.eval()
    return np.concatenate([forward(model,d,d.vi[i:i+BATCH],False)[0].cpu().numpy()
                          for i in range(0,len(d.vi),BATCH)])


def history(d):
    cfg=json.loads((OLD/'config.json').read_text())
    assert cfg['split']==CUT and cfg['hours']==len(d.vi)
    assert hashlib.sha256((ROOT/'data/kaggle_bances_v3/notebook4245203b04.ipynb').read_bytes()).hexdigest()==cfg['original_sha256']
    names=[f'original_{name}_s{seed}' for name,seeds in (
        ('A_unet96',(0,1)),('A_dil128',(10,11)),('S_noclim',(20,21)),
        ('L_ctx_long',(30,31))) for seed in seeds]
    original=np.stack([np.load(OLD/f'{name}.npy',allow_pickle=False).astype('float64') for name in names])
    assert original.shape==(8,*d.truth.shape) and np.isfinite(original).all()
    weights=np.repeat(np.asarray(cfg['variable_weights'],dtype='float64')/2,2,axis=0)
    assert np.allclose(weights.sum(0),1)
    old=np.einsum('mnhwv,mv->nhwv',original,weights)
    old[...,0]=np.clip(old[...,0],0,100)
    return names,original,old


def compare(d,labels,root=HERE,prefix='1C'):
    names,original,old=history(d)
    bdir=OUT/'1B/uniform1'
    assert np.array_equal(np.load(bdir/'VAL3_times.npy',allow_pickle=False),d.times[d.vi])
    inputs={'1B_uniform':np.load(bdir/'VAL3.npy',allow_pickle=False),
            'historical':old}
    for label in labels:
        dest=root/label
        assert np.array_equal(np.load(dest/'VAL3_times.npy',allow_pickle=False),d.times[d.vi])
        inputs[prefix+'_'+label]=np.load(dest/'VAL3.npy',allow_pickle=False)
    assert all(p.shape==d.truth.shape and np.isfinite(p).all() for p in inputs.values())
    correlations={name:{var:{ref:float(np.corrcoef((pred[...,j]-d.truth[...,j]).ravel(),
        (original[i,...,j]-d.truth[...,j]).ravel())[0,1]) for i,ref in enumerate(names)}
        for j,var in enumerate(VARS)} for name,pred in inputs.items() if name!='historical'}
    blends={name:{str(w):summary(d,(1-w)*old+w*pred) for w in (.1,.2,.3,.4)}
            for name,pred in inputs.items() if name.startswith(prefix+'_')}
    result=dict(models={name:summary(d,p) for name,p in inputs.items()},
                fixed_blends=blends,correlations_conditional=correlations,
                historical_names=names, val_denominators_from_val3=d.denom.tolist(),
                caveat='Historical OOF arrays lack row IDs: correlations and blends conditional on matching the verified notebook source, split, ordering and shape; VAL3 model/epoch selection is in-sample, not an independent holdout. CLIM and training denominators fitted before cutoff.')
    (root/'comparison.json').write_text(json.dumps(result,indent=2))
    print('COMPARISON',json.dumps(result),flush=True)
    return result


def train(d,label,seed,preflight=False,root=HERE,net=Net1C,width=WIDTH):
    dest=root/('preflight' if preflight else label)
    assert not dest.exists() or (preflight and not any(dest.iterdir())),f'Output already exists; refusing overwrite: {dest}'
    assert dest.parent.is_dir()
    dest.mkdir(exist_ok=preflight)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark=False
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    model=net(width).cuda()
    count=sum(p.numel() for p in model.parameters())
    if net is not Net1C:
        assert count>=2_620_692, f'Capacity variant smaller than 1B: {count}'
    with torch.no_grad():
        initial=predict(model,d)
        physical=np.concatenate([d.physical(d.batch(d.vi[i:i+BATCH],False)[1],
                            d.batch(d.vi[i:i+BATCH],False)[3])[0].cpu().numpy()
                            for i in range(0,len(d.vi),BATCH)])
        assert np.array_equal(initial,physical),'Zero-head must equal physics'
    ema=copy.deepcopy(model).eval()
    opt=torch.optim.AdamW(model.parameters(),lr=1e-3,weight_decay=.01)
    indices=d.ti if label=='uniform1' or preflight else np.concatenate((d.ti,
        d.ti[np.isin(np.array([int(t[4:6]) for t in d.times[d.ti]]),(5,6))]))
    steps=(len(indices)+BATCH-1)//BATCH
    schedule=torch.optim.lr_scheduler.OneCycleLR(opt,max_lr=1e-3,total_steps=steps*EPOCHS)
    scaler=torch.amp.GradScaler('cuda')
    rng=np.random.default_rng(seed)
    config=dict(phase='1C',label=label,seed=seed,offsets=OFFSETS,epochs=EPOCHS,
        batch_size=BATCH,num_workers=0,width=width,parameters=count,
        sampled_rows=len(indices),train_rows=len(d.ti),val_rows=len(d.vi),steps_per_epoch=steps,
        train_denominators=d.train_denom.tolist(),val_denominators=d.denom.tolist(),
        dataset_sha256=hashlib.sha256((ROOT/'data/train.npz').read_bytes()).hexdigest())
    if net is not Net1C:
        config['architecture']=net.__name__
    (dest/'config.json').write_text(json.dumps(config,indent=2))
    best=np.full(4,np.inf)
    best_epochs=np.zeros(4,dtype=int)
    best_pred=np.empty_like(d.truth)
    log=[]
    step=0
    started=time.monotonic()
    for epoch in range(1,(1 if preflight else EPOCHS)+1):
        t0=time.monotonic()
        model.train()
        losses=[]
        order=rng.permutation(indices)
        for offset in range(0,len(indices),BATCH):
            pred,y=forward(model,d,order[offset:offset+BATCH])
            with torch.amp.autocast('cuda',enabled=False):
                loss=torch.sqrt((((pred-y)/d.denom_gpu)**2).mean((0,1,2))+1e-6).mean()
            if not bool(torch.isfinite(loss)):
                raise RuntimeError('Nonfinite loss')
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
            old_scale=scaler.get_scale()
            scaler.step(opt)
            scaler.update()
            if scaler.get_scale()<old_scale:
                raise RuntimeError('Skipped optimizer step due to AMP overflow')
            schedule.step()
            step+=1
            decay=min(.995,(1+step)/(10+step))
            with torch.no_grad():
                for p,q in zip(model.parameters(),ema.parameters()):q.lerp_(p,1-decay)
                for p,q in zip(model.buffers(),ema.buffers()):q.copy_(p)
            losses.append(float(loss.detach()))
        torch.cuda.synchronize()
        row=dict(epoch=epoch,seconds=time.monotonic()-t0,loss=float(np.mean(losses)),
            steps=step,peak_allocated_GiB=torch.cuda.max_memory_allocated()/2**30,
            peak_reserved_GiB=torch.cuda.max_memory_reserved()/2**30)
        if row['peak_reserved_GiB']>=2.5:
            raise RuntimeError(f'Exceeded 2.5 GiB cap: {row}')
        if preflight:
            row['estimated_run_minutes']=(row['seconds']+4)*EPOCHS/60
            (dest/'preflight.json').write_text(json.dumps(row,indent=2))
            print('PREFLIGHT',json.dumps(row),flush=True)
            if row['estimated_run_minutes']>=10:
                raise RuntimeError('Estimated >10 minutes; shrink architecture before training')
            return row
        pv=predict(ema,d)
        row['val']=summary(d,pv)
        for j,var in enumerate(VARS):
            rmse=row['val']['total']['rmse'][var]
            if rmse<best[j]:
                best[j]=rmse
                best_epochs[j]=epoch
                best_pred[...,j]=pv[...,j]
                torch.save(dict(epoch=epoch,variable=var,model=ema.state_dict(),
                                config=config,mu=d.mu,sd=d.sd,clim=d.clim,
                                scale=d.scale.cpu(),split=CUT),dest/f'best_{var}.pt')
        log.append(row)
        (dest/'epochs.json').write_text(json.dumps(log,indent=2))
        if epoch==1 or epoch%5==0 or epoch==EPOCHS:
            print(label,json.dumps(row),flush=True)
    assert step==steps*EPOCHS and np.isfinite(best_pred).all()
    np.save(dest/'VAL3.npy',best_pred)
    np.save(dest/'VAL3_times.npy',d.times[d.vi])
    report=dict(label=label,best_epoch=dict(zip(VARS,best_epochs.tolist())),
                wall_seconds=time.monotonic()-started,peak_allocated_GiB=row['peak_allocated_GiB'],
                peak_reserved_GiB=row['peak_reserved_GiB'],val=summary(d,best_pred))
    (dest/'report.json').write_text(json.dumps(report,indent=2))
    print('RESULT',json.dumps(report),flush=True)
    del model,ema,opt
    torch.cuda.empty_cache()
    return report


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--preflight',action='store_true')
    args=parser.parse_args()
    assert torch.cuda.is_available() and torch.cuda.get_device_properties(0).total_memory<5*2**30
    assert HERE.is_dir(),f'Create an empty destination first: {HERE}'
    d=data()
    if args.preflight:
        train(d,'uniform1',SEED,preflight=True)
        return
    assert (HERE/'preflight/preflight.json').is_file(),'preflight required'
    a=train(d,'uniform1',SEED)
    c=compare(d,['uniform1'])
    if a['val']['total']['score']>.370812 or c['fixed_blends']['1C_uniform1']['0.3']['total']['score']>.405238:
        print('SECOND_SEED: criterion met',flush=True)
        train(d,'may_jun_x2',SEED+1)
        compare(d,['uniform1','may_jun_x2'])
    else:
        print('SECOND_SEED: omitted; criterion not met',flush=True)


if __name__=='__main__':
    main()
