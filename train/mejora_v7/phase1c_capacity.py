"""Capacity correction; separate 1C/capacity outputs, never touches initial 1C."""
import argparse
import torch
from model_1c_capacity import Net1CCapacity
from phase1c import HERE, SEED, compare, data, train

ROOT=HERE/'capacity'
WIDTH=64


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--preflight',action='store_true')
    args=p.parse_args()
    assert torch.cuda.is_available() and torch.cuda.get_device_properties(0).total_memory<5*2**30
    assert ROOT.is_dir(), f'Create empty capacity directory first: {ROOT}'
    d=data()
    if args.preflight:
        train(d,'uniform1',SEED,preflight=True,root=ROOT,net=Net1CCapacity,width=WIDTH)
        return
    assert (ROOT/'preflight/preflight.json').is_file(),'capacity preflight required'
    a=train(d,'uniform1',SEED,root=ROOT,net=Net1CCapacity,width=WIDTH)
    report=compare(d,['uniform1'],root=ROOT,prefix='1C_capacity')
    if a['val']['total']['score']>.370812 or report['fixed_blends']['1C_capacity_uniform1']['0.3']['total']['score']>.405238:
        print('CAPACITY SECOND SEED: criterion met',flush=True)
        train(d,'may_jun_x2',SEED+1,root=ROOT,net=Net1CCapacity,width=WIDTH)
        compare(d,['uniform1','may_jun_x2'],root=ROOT,prefix='1C_capacity')
    else:
        print('CAPACITY SECOND SEED: omitted; criterion not met',flush=True)


if __name__=='__main__':
    main()
