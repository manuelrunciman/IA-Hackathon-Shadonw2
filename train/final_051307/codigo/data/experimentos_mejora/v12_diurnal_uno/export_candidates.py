"""Frozen tree inference on two spectral/conv blends; no model training or submit."""
import csv
import importlib.util
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
V11=HERE.parent/'v11_diurnal_convnext'
sys.path.insert(0,str(V11))
spec=importlib.util.spec_from_file_location('frozen_v11_export',V11/'candidates.py')
v11=importlib.util.module_from_spec(spec)
spec.loader.exec_module(v11)
P=v11.p
EXP=v11.EXP
FROZEN=EXP/'stacker_v6_fulloof/export_630/final_blend/blend_final_v6Tab630_65_v5A422_35_3s4.csv'
CHECK=V11/'blend_v11_7_v6Tab65_v5A35.csv'
NAMES=('blend_v11_5_v12_4_v6Tab65_v5A35.csv','blend_v11_6_v12_6_v6Tab65_v5A35.csv')


def main():
    assert os.environ.get('PYTHONDONTWRITEBYTECODE')=='1' and sys.dont_write_bytecode
    prior=HERE/'candidates_report.json'
    if prior.exists():
        previous=json.loads(prior.read_text(encoding='utf-8'))['outputs']
        assert set(previous)==set(NAMES)
        assert all(P.sha(HERE/name)==previous[name]['sha256'] for name in NAMES)
    else:
        assert all(not (HERE/name).exists() for name in NAMES)
    r6=json.loads((v11.V6/'report.json').read_text(encoding='utf-8'))
    r5=json.loads((v11.V5/'report.json').read_text(encoding='utf-8'))
    report=json.loads((HERE/'faseb_5seeds/manifest.json').read_text(encoding='utf-8'))
    previous=json.loads((V11/'phaseb_report.json').read_text(encoding='utf-8'))
    assert len(r6['models_630'])==24 and len(r5['models_422'])==108
    assert P.sha(P.ROOT/'data/train.npz')==r6['inputs']['train']==r5['inputs']['train']
    assert P.sha(P.ROOT/'data/test.npz')==r6['inputs']['test']==r5['inputs']['test']
    with np.load(P.ROOT/'data/test.npz',allow_pickle=False) as z, np.load(P.ROOT/'data/static.npz',allow_pickle=False) as st:
        assert 'Y' not in z.files
        x,times=z['X'].copy(),z['times'].astype(str)
        static={k:st[k].copy() for k in st.files}
    selected=np.flatnonzero([int(t[-2:])%3==0 for t in times]); stamps=times[selected]
    assert len(stamps)==264 and not any(t.startswith('20240731') for t in times)
    sample=pd.read_csv(P.ROOT/'data/sample_submission.csv',dtype=str,keep_default_na=False)
    ids=sample.id.to_numpy()
    assert sample.columns.tolist()==['id',*P.VARS] and sample.id.is_unique and len(ids)==646800
    suffix=np.asarray([f'_{r:02d}_{c:02d}' for r in range(70) for c in range(35)])
    assert np.array_equal(ids.reshape(264,2450),stamps[:,None]+suffix[None,:])
    _,parent=v11.v5.v4.old.frame(v11.v5.v4.old.P,ids)
    assert P.sha(v11.v5.v4.old.P)==r6['inputs']['P']==r5['inputs']['P']
    phase=v11.npz(EXP/'1c_capacity_faseb_3seeds/pred_1c_capacity_faseb_3seeds.npz',r6['inputs']['phase'],stamps)
    seq=v11.npz(EXP/'seq24_v9_faseb_3seeds/pred_seq24_v9_faseb_3seeds.npz',r6['inputs']['seq24'],stamps)
    old=v11.npz(V11/'phaseb_mean.npz',previous['npz_sha256'],stamps,'predictions')
    new=v11.npz(HERE/'faseb_5seeds/pred_v12_5seeds_solo.npz',report['npz_sha256'],stamps,'predictions')
    hours=np.repeat([int(t[-2:]) for t in stamps],2450)
    reference=json.loads(CHECK.with_suffix('.meta.json').read_text(encoding='utf-8'))
    assert P.sha(CHECK)==reference['sha256']
    assert P.sha(FROZEN)==json.loads(FROZEN.with_suffix('.meta.json').read_text())['sha256']

    def evaluate(raw, base_float32=False):
        raw[...,0]=np.clip(raw[...,0],0,100)
        pred=raw.astype('float32')
        basic,names=v11.v5.old.v2.features(pred,x,times,static,selected)
        t,tn=v11.v5.v4.diurnal(pred,x,times,static,selected,basic,names)
        uv,un=v11.v5.wind.wind_features(pred,x,times,static,selected,basic,names)
        assert t.shape==(646800,107) and uv.shape==(646800,92) and np.array_equal(t[:,:73],uv[:,:73])
        for matrix,nms,prefix,offsets,vars_ in ((uv,names,'pred',(-3,3),P.VARS),
                (uv,names,'gfs',(-3,3),P.VARS),
                (t,tn,'diurnal_gfs',(-6,6,-12,12,-24,24),P.VARS),
                (uv,un,'wind_gfs',(-6,6),('U','V'))):
            v11.masks(matrix,nms,stamps,times,prefix,offsets,vars_)
        corr6=v11.correction(v11.V6,r6,t,uv,hours)
        corr5=v11.correction(v11.V5,r5,t,uv,hours)
        # Reproduce the previously verified frozen 65/35 application on raw float64 bases.
        out=(pred if base_float32 else raw).reshape(-1,4).astype('float64').copy()
        for regime,alpha in v11.ALPHA.items():
            rows=hours==0 if regime=='00' else hours!=0
            out[rows,1:]+=np.asarray(alpha)*(.65*corr6[rows]+.35*corr5[rows])
        out[:,0]=np.clip(out[:,0],0,100)
        assert np.isfinite(out).all()
        return out

    # Gate the same frozen stackers on the historical 7% v11 base before any export.
    gate_raw=.86*parent.reshape(264,70,35,4).astype('float64') + .03*phase.astype('float64') + \
             .04*seq.astype('float64') + .07*old.astype('float64')
    gate=evaluate(gate_raw)
    with CHECK.open(encoding='utf-8',newline='') as f:
        reader=csv.reader(f)
        assert next(reader)==['id',*P.VARS]
        for k,(id_,row) in enumerate(zip(ids,reader,strict=True)):
            assert row==[id_,*(f'{value:.3f}' for value in gate[k])],k
    (HERE/'reproduction_gate.json').write_text(json.dumps({'reference_sha256':P.sha(CHECK),
        'rows':len(ids),'serialized_mismatches':0,'caveat':'Frozen tree reproduction on v11 7% before v12 export.'},indent=2),encoding='utf-8')
    print('GATE PASS',len(ids),'zero mismatches',flush=True)
    outputs={}
    for name,wp,w11,w12 in zip(NAMES,(.84,.81),(.05,.06),(.04,.06),strict=True):
        raw=wp*parent.reshape(264,70,35,4).astype('float64')+.03*phase.astype('float64')+ \
            .04*seq.astype('float64')+w11*old.astype('float64')+w12*new.astype('float64')
        value=evaluate(raw,base_float32=True)
        with (HERE/name).open('w',encoding='utf-8',newline='') as f:
            writer=csv.writer(f,lineterminator='\n')
            writer.writerow(('id',*P.VARS))
            for id_,row in zip(ids,value,strict=True):
                writer.writerow((id_,*(f'{v:.3f}' for v in row)))
        outputs[name]={'sha256':P.sha(HERE/name),'rows':len(ids),
                       'base_weights':{'P':wp,'1C':.03,'seq24':.04,'v11':w11,'v12':w12}}
        print('EXPORT',name,outputs[name],flush=True)
    (HERE/'candidates_report.json').write_text(json.dumps({'outputs':outputs,'alpha':v11.ALPHA,
        'frozen_models':{'v6':24,'v5':108},'reproduction_gate':0},indent=2),encoding='utf-8')


if __name__=='__main__':
    main()
