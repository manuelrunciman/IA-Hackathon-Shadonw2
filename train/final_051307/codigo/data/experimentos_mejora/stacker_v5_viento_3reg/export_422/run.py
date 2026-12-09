"""Refit V5-A on 310 OOF + 112 VAL3 labels; export only after historical gates."""
import csv
import hashlib
import importlib.util
import json
import os
import sys
from datetime import datetime, timedelta
from pathlib import Path

import catboost as cb
import lightgbm as lgb
import numpy as np
import pandas as pd
import torch
import xgboost as xgb

HERE = Path(__file__).resolve().parent
EXP = HERE.parents[1]
ROOT = EXP.parents[1]
NAME = 'blend_051034_1c3_seq24_4_v5A_422.csv'


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


v5 = load('v5_frozen', HERE.parent/'run.py')
v4 = v5.v4
ens = v5.ref
ref = v4.old.v2.old
recipe = v4.old.v2
base_ref = v4.old
history_dir = EXP/'lgbm_stacker_v2_ens422'
phase_dir = EXP/'1c_capacity_faseb_3seeds'
seq_dir = EXP/'seq24_v9_faseb_3seeds'
v4_dir = EXP/'stacker_v4_multifam/export_422'


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(4 << 20), b''):
            h.update(block)
    return h.hexdigest()


def verified_npz(path, expected, times):
    assert digest(path) == expected, path
    with np.load(path, allow_pickle=False) as data:
        assert set(data.files) == {'pred', 'times'} and np.array_equal(data['times'].astype(str), times)
        p = data['pred'].copy()
    assert p.shape == (264,70,35,4) and p.dtype == np.float32 and np.isfinite(p).all()
    return p


def check_masks(matrix, names, stamp, chosen, timeline, offsets, prefix, variables):
    k = np.flatnonzero(chosen == stamp)
    assert len(k) == 1, stamp
    original = datetime.strptime(stamp, '%Y%m%d%H')
    view = matrix.reshape(264,2450,-1)[int(k[0])]
    available = set(timeline)
    for offset in offsets:
        step = 1 if offset > 0 else -1
        route = [(original + timedelta(hours=step*i)).strftime('%Y%m%d%H') for i in range(1,abs(offset)+1)]
        valid = all(t in available for t in route)
        mask = view[:,names.index(f'{prefix}_mask_{offset}')]
        assert np.all(mask == int(valid)), (stamp,prefix,offset)
        if not valid:
            for var in variables:
                assert not view[:,names.index(f'{prefix}_delta_{offset}_{var}')].any(), (stamp,prefix,offset,var)


def save(report):
    (HERE/'report.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n',encoding='utf-8')


def main():
    assert __debug__ and sys.dont_write_bytecode and os.environ.get('PYTHONDONTWRITEBYTECODE') == '1'
    assert not (HERE/NAME).exists() and not (HERE/'report.json').exists() and not (HERE/'models_422').exists()
    torch.set_num_threads(2)
    selection = json.loads((HERE.parent/'selection.json').read_text(encoding='utf-8'))
    previous = json.loads((HERE.parent/'report.json').read_text(encoding='utf-8'))
    history = json.loads((history_dir/'report.json').read_text(encoding='utf-8'))
    phase = json.loads((phase_dir/'report.json').read_text(encoding='utf-8'))
    seq = json.loads((seq_dir/'report.json').read_text(encoding='utf-8'))
    assert selection['fit_hours'] == 190 and selection['select_hours'] == 120
    assert previous['selection'] == selection['fold3_choices'] and len(selection['variants']) == 15
    assert all(abs(previous['gate'][s]['global']['score']-score)<1e-6 for s,score in
               {'E_base':.380964,'FNO':.325626,'strong_v8':.361937}.items())
    assert digest(ROOT/'data/train.npz') == history['inputs']['train']
    assert digest(ROOT/'data/test.npz') == history['inputs']['test']
    assert digest(base_ref.V1/'oof_1b_prejune.npy') == history['inputs']['oof']
    assert digest(base_ref.P) == history['inputs']['P']
    assert (lgb.__version__,cb.__version__,xgb.__version__) == tuple(
        json.loads((EXP/'stacker_v4_multifam/report.json').read_text())['versions'][s]
        for s in ('lightgbm','catboost','xgboost'))
    x,y,times,st,oof,ids310,val,b,_,identity = ref.load()
    assert len(ids310) == 310 and len(val) == 112 and np.array_equal(times[ids310],
        np.load(base_ref.V1/'oof_1b_times.npy',allow_pickle=False))
    assert np.array_equal(times[val],np.load(EXP/'1B/uniform1/VAL3_times.npy',allow_pickle=False))
    original310,names = recipe.features(oof,x,times,st,ids310)
    original112,names112 = recipe.features(b,x,times,st,val)
    assert names == names112 == history['features'] and original310.shape == (310*2450,73)
    t310,tnames = v4.diurnal(oof,x,times,st,ids310,original310,names)
    t112,tnames112 = v4.diurnal(b,x,times,st,val,original112,names)
    w310,wnames = v5.wind.wind_features(oof,x,times,st,ids310,original310,names)
    w112,wnames112 = v5.wind.wind_features(b,x,times,st,val,original112,names)
    assert tnames == tnames112 == selection['features_T'] and len(tnames) == 107
    assert wnames == wnames112 == selection['features_UV'] and len(wnames) == 92
    assert np.array_equal(t310[:,:73],original310) and np.array_equal(w310[:,:73],original310)
    assert np.array_equal(t112[:,:73],original112) and np.array_equal(w112[:,:73],original112)
    train_t = np.concatenate((t310,t112))
    train_w = np.concatenate((w310,w112))
    labels = np.concatenate(((y[ids310]-oof).reshape(-1,4),(y[val]-b).reshape(-1,4)))
    hours = np.repeat([int(t[-2:]) for t in np.concatenate((times[ids310],times[val]))],2450)
    assert len(labels) == 422*2450 and np.isfinite(labels).all()
    del original310,original112,t310,t112,w310,w112

    with np.load(ROOT/'data/test.npz',allow_pickle=False) as f:
        assert 'Y' not in f.files and {'X','times'} <= set(f.files)
        test_x,test_times = f['X'].copy(),f['times'].astype(str)
    assert test_x.shape == (792,17,13,4) and np.isfinite(test_x).all()
    assert len(set(test_times)) == len(test_times) and np.all(test_times[:-1]<test_times[1:])
    selected = np.flatnonzero([int(t[-2:])%3==0 for t in test_times])
    chosen = test_times[selected]
    assert len(chosen)==264 and not any(t.startswith('20240731') for t in test_times)
    sample = pd.read_csv(ROOT/'data/sample_submission.csv',dtype=str,keep_default_na=False)
    ids = sample.id.to_numpy()
    suffix = np.array([f'_{r:02d}_{c:02d}' for r in range(70) for c in range(35)])
    assert sample.columns.tolist() == ['id','RH','T','U','V'] and len(ids)==646800 and sample.id.is_unique
    assert np.array_equal(ids.reshape(264,2450),chosen[:,None]+suffix[None,:])
    frame,p = base_ref.frame(base_ref.P,ids)
    assert digest(base_ref.P) == base_ref.EXPECTED_P
    control_frame,control = base_ref.frame(history_dir/'blend_051034_v2ens422_a100.csv',ids)
    phase_pred = verified_npz(phase_dir/'pred_1c_capacity_faseb_3seeds.npz',phase['phaseb_npz_sha256'],chosen)
    seq_pred = verified_npz(seq_dir/'pred_seq24_v9_faseb_3seeds.npz',seq['pred_sha256']['npz'],chosen)
    assert seq['gate']['max_abs_three_decimals'] == 0
    source = (.93*p.reshape(264,70,35,4)+.03*phase_pred.astype('float64')+
              .04*seq_pred.astype('float64'))
    source[...,0] = np.clip(source[...,0],0,100)
    reference_path = seq_dir/'blend_051034_1c3_seq24_4_v2ens422.csv'
    historical,reference = base_ref.frame(reference_path,ids)
    expected_rh = np.fromiter((float(f'{v:.3f}') for v in source[...,0].flat),dtype='float64',count=len(ids))
    assert np.array_equal(expected_rh,reference[:,0])
    print('GATE RH: 0 textual differences vs frozen blend; score 0.51211 is not measured',flush=True)
    full = source.astype('float32')
    uv,uvnames = recipe.features(full,test_x,test_times,st,selected)
    t,tactual = v4.diurnal(full,test_x,test_times,st,selected,uv,uvnames)
    w,wactual = v5.wind.wind_features(full,test_x,test_times,st,selected,uv,uvnames)
    assert uvnames == names and tactual == tnames and wactual == wnames
    assert np.array_equal(uv,t[:,:73]) and np.array_equal(uv,w[:,:73])
    for stamp in ('2024070200','2024080421','2024073021','2024080100'):
        for prefix,mat,ns,offsets,vars_ in (
            ('gfs',uv,names,(-3,3),('RH','T','U','V')),
            ('pred',uv,names,(-3,3),('RH','T','U','V')),
            ('diurnal_gfs',t,tnames,(-6,6,-12,12,-24,24),('RH','T','U','V')),
            ('wind_gfs',w,wnames,(-6,6),('U','V'))):
            check_masks(mat,ns,stamp,chosen,test_times,offsets,prefix,vars_)
    assert not (HERE/'models_422').exists()
    report = {'inputs':{'train':history['inputs']['train'],'test':history['inputs']['test'],
        'oof':history['inputs']['oof'],'P':history['inputs']['P'],'selection':digest(HERE.parent/'selection.json'),
        'phase':digest(phase_dir/'pred_1c_capacity_faseb_3seeds.npz'),
        'seq24':digest(seq_dir/'pred_seq24_v9_faseb_3seeds.npz')},
        'feature_counts':{'T':107,'U_V':92,'baseline':73},'training_hours':{'oof':310,'val3':112},
        'gate':{'RH_text_identical_frozen_blend':True},
        'models_422':{},'outputs':{},'warning':'VAL3 labels included in refit; no independent VAL3 score or test score.'}
    (HERE/'models_422').mkdir()
    corrections = np.zeros((len(ids),3),dtype='float32')
    test_hours = np.repeat([int(t[-2:]) for t in chosen],2450)
    cfg = {**history['config'],'num_threads':v4.THREADS}
    for regime in ('00','03-21'):
        tr = np.flatnonzero(hours==0 if regime=='00' else hours!=0)
        te = np.flatnonzero(test_hours==0 if regime=='00' else test_hours!=0)
        for j,var in enumerate('TUV',1):
            row = selection['variants'][f'A_{regime}_{var}']
            xf,tf,fn = (train_t,t,tnames) if var=='T' else (train_w,w,wnames)
            assert abs(sum(row['weights'].values())-1)<1e-12
            assert abs(sum(row['lgbm_subfamily_weights'].values())-1)<1e-12
            for family,seeds in zip(ens.FAMILIES,ens.SEEDS):
                rounds_list = row['iterations'][family]
                assert len(rounds_list)==len(seeds)
                for seed,rounds in zip(seeds,rounds_list):
                    assert 1<=rounds<=800
                    path = HERE/'models_422'/f'{regime}_{var}_lgbm_{family}_{seed}.txt'
                    model = lgb.train(ens.params(family,seed,cfg),
                        lgb.Dataset(xf[tr],label=labels[tr,j],feature_name=fn),num_boost_round=rounds)
                    model.save_model(str(path))
                    weight = row['weights']['lgbm']*row['lgbm_subfamily_weights'][family]/len(seeds)
                    report['models_422'][path.name] = {'sha256':digest(path),'iterations':rounds,'weight':weight,'features':len(fn)}
                    if weight: corrections[te,j-1] += weight*model.predict(tf[te],num_threads=v4.THREADS)
                    del model
                    print('REFIT',path.name,flush=True)
            for seed,rounds in zip(v4.SEEDS,row['iterations']['catboost']):
                assert 1<=rounds<=800
                path = HERE/'models_422'/f'{regime}_{var}_catboost_{seed}.cbm'
                model = v4.cb_model(seed,rounds,xf[tr],labels[tr,j])
                model.save_model(str(path))
                weight = row['weights']['catboost']/len(v4.SEEDS)
                report['models_422'][path.name] = {'sha256':digest(path),'iterations':rounds,'weight':weight,'features':len(fn)}
                if weight: corrections[te,j-1] += weight*model.predict(tf[te])
                del model
                print('REFIT',path.name,flush=True)
            for seed,rounds in zip(v4.SEEDS,row['iterations']['xgboost']):
                assert 1<=rounds<=800
                path = HERE/'models_422'/f'{regime}_{var}_xgboost_{seed}.json'
                model = v4.xgb_model(seed,rounds,xf[tr],labels[tr,j])
                model.save_model(str(path))
                weight = row['weights']['xgboost']/len(v4.SEEDS)
                report['models_422'][path.name] = {'sha256':digest(path),'iterations':rounds,'weight':weight,'features':len(fn)}
                if weight: corrections[te,j-1] += weight*v4.predict_xgb(model,tf[te])
                del model
                print('REFIT',path.name,flush=True)
            save(report)
    assert len(report['models_422'])==6*(14+2+2)
    output = source.reshape(-1,4).copy()
    for regime in ('00','03-21'):
        mask = test_hours==0 if regime=='00' else test_hours!=0
        for j,alpha in enumerate(base_ref.ALPHA[regime],1):
            output[mask,j] += alpha*corrections[mask,j-1]
    assert base_ref.ALPHA == {'00':(.5625,.75,.75),'03-21':(.45,.60,.45)}
    assert np.isfinite(output).all()
    with (HERE/NAME).open('x',encoding='utf-8',newline='') as f:
        writer = csv.writer(f)
        writer.writerow(('id','RH','T','U','V'))
        for id_,rh,row in zip(ids,historical.RH.to_numpy(),output[:,1:]):
            writer.writerow((id_,rh,*(f'{v:.3f}' for v in row)))
    report['outputs'][NAME] = {'sha256':digest(HERE/NAME),'rows':len(ids)}
    save(report)
    print('EXPORT',NAME,report['outputs'][NAME]['sha256'],flush=True)


if __name__=='__main__':
    main()
