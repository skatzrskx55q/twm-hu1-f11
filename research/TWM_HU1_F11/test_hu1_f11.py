#!/usr/bin/env python3
"""Independent F11 verification from a fresh extracted artifact.
Set TWM_FULL_REPLAY=1 for both full 90-step rollout replays.
"""
import json,hashlib,os,sys
from pathlib import Path
import numpy as np
import torch
from hu1_f11 import (ROOT,P,SHA,load_parents,data,load,Independent,CrossMask,
                     score_all,base_score,pick,upstream,rollout)
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def main():
    lines=(ROOT/'MANIFEST_SHA256.txt').read_text().splitlines()
    for line in lines:
        if not line.strip():continue
        he,path=line.split('  ',1)
        assert sha(ROOT/path)==he,path
    assert sha(ROOT/'PROTOCOL_FROZEN_BEFORE_TRAIN.json')==SHA
    assert sha(ROOT/'upstream_F10.zip')==P['parent_sha256']
    f10,f9=upstream()
    q=torch.randn(2,16,122,generator=torch.Generator().manual_seed(12))
    b=torch.randn(2,2,16,generator=torch.Generator().manual_seed(15))
    pm=torch.tensor([3,0,7,14,15,9,10,13,1,2,6,11,4,5,8,12])
    for cls in (Independent,CrossMask):
        n=cls().eval()
        x,_=n(q,b);y,_=n(q[:,pm],b[:,:,pm])
        assert torch.allclose(x[:,:,pm],y,atol=2e-5)
        assert torch.allclose(x,b,atol=1e-7)
    for seed in P['seeds']:
        f10,f9,g,parents,bm,net9=load_parents(seed)
        dd=data(seed,'exam',g,f9)
        assert all(x>0 for x in dd['alias'].ravel())
        assert len(set(dd['ws']))==len(dd['ws'])
        arms={a:load(seed,a) for a in P['training']['arms']}
        for net in arms.values():net.eval()
        sc=score_all(dd['q'],bm,net9,f9,arms)
        with np.load(ROOT/'results'/f'exam_scores_{seed}.npz') as original:
            for name in ('F9-PAIR','independent','cross_mask'):
                key=name.replace('-','_')
                np.testing.assert_allclose(sc[name].numpy(),original[key],rtol=1e-6,atol=1e-6)
        exam=json.loads((ROOT/'results'/f'exam_{seed}.json').read_text())
        assert exam['world_seeds']==dd['ws']
        # Verify exact decisions and numeric legality are not reconstructed from aggregate stats.
        ck=f10.probe(P['parent_f10'][str(seed)])
        for i,ws in enumerate(dd['ws'][:4]):
            sp=f10.selected_support(seed,ws,g,parents,P['data']['exam']['graphs'],
                                    f9.f0.HELDOUT_COEFF,f9)
            for mode in (0,1):
                rec=exam['query_records'][2*i+mode]
                assert rec['ws']==ws and rec['mode']==mode
                belief=float(f10.predict_probe(ck,sp['features'][mode])[0])
                assert abs(belief-rec['belief'])<1e-8
                for arm in sc:
                    p=pick(sc[arm][i],belief)
                    assert p==rec['models'][arm]['active']
                    assert bool(dd['legal'][i,p])==rec['models'][arm]['legal']
        # Assert no GT semantics needed by inference after q has been generated.
        q0=dd['q'][:1]
        old=f9.f5.offline_label
        def forbidden(*args,**kwargs):
            raise AssertionError('oracle label was called by inference')
        f9.f5.offline_label=forbidden
        try:
            test=score_all(q0,bm,net9,f9,arms)
            for arm in test:assert 0<=pick(test[arm][0],.5)<16
        finally:
            f9.f5.offline_label=old
    if os.environ.get('TWM_FULL_REPLAY')=='1':
        for seed in P['seeds']:
            old=sha(ROOT/'results'/f'rollout_{seed}.json')
            rollout(seed)
            assert sha(ROOT/'results'/f'rollout_{seed}.json')==old,seed
    print('PASS: manifest, archive parent, checkpoints, 16-mask permutation, EXAM regeneration,'
          ' oracle-free scorer, and optional H90 rollout replay')
if __name__=='__main__': main()
