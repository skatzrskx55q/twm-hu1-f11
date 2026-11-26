#!/usr/bin/env python3
"""H-U1-F11. Cross-mask comparison vs per-mask residual on frozen F9-PAIR.
True regimes occur ONLY as training labels / known-mode diagnostic. Active
inference uses frozen F10 observed-transition probe, without oracle repair.
"""
from __future__ import annotations
import json, hashlib, os, sys, copy, zipfile, argparse, time, random
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
ROOT=Path(__file__).resolve().parent
P=json.loads((ROOT/'PROTOCOL_FROZEN_BEFORE_TRAIN.json').read_text())
SHA=hashlib.sha256((ROOT/'PROTOCOL_FROZEN_BEFORE_TRAIN.json').read_bytes()).hexdigest()
assert SHA==(ROOT/'PROTOCOL_SHA256.txt').read_text().strip()
torch.set_num_threads(1)

def upstream():
    d=ROOT/'upstream_F10'
    if not (d/'hu1_f10.py').exists():
        with zipfile.ZipFile(ROOT/'upstream_F10.zip') as z:
            for name in z.namelist():
                pp=Path(name)
                if pp.is_absolute() or '..' in pp.parts: raise RuntimeError('unsafe ZIP')
            z.extractall(ROOT)
        (ROOT/'TWM_HU1_F10').rename(d)
    sys.path.insert(0,str(d))
    import hu1_f10 as f10
    f9=f10.parent()
    return f10,f9

class Independent(nn.Module):
    def __init__(self):
        super().__init__()
        self.feat=nn.Sequential(nn.Linear(122,64),nn.SiLU(),nn.Linear(64,64),nn.SiLU())
        self.out=nn.Linear(64,2)
        nn.init.zeros_(self.out.weight);nn.init.zeros_(self.out.bias)
    def forward(self,q,base):
        r=self.out(self.feat(q)).transpose(1,2)
        return base+r,r

class CrossMask(nn.Module):
    """Content-only cross-candidate attention, no index/position encoding."""
    def __init__(self):
        super().__init__()
        self.feat=nn.Sequential(nn.Linear(122,64),nn.SiLU(),nn.Linear(64,64),nn.SiLU())
        self.attn=nn.MultiheadAttention(64,4,batch_first=True)
        self.norm=nn.LayerNorm(64)
        self.out=nn.Linear(64,2)
        nn.init.zeros_(self.out.weight);nn.init.zeros_(self.out.bias)
    def forward(self,q,base):
        h=self.feat(q)
        a=self.attn(h,h,h,need_weights=False)[0]
        r=self.out(self.norm(h+a)).transpose(1,2)
        return base+r,r

def load_parents(seed):
    f10,f9=upstream()
    p9=P['parent_f9'][str(seed)]
    g,parents,bm=f9.frozen(p9)
    f9net=f9.load(p9,'PAIR').eval()
    for n in (f9net,bm,g): 
        for p in n.parameters():p.requires_grad_(False)
    return f10,f9,g,parents,bm,f9net

def data(seed,split,g,f9):
    cfg=P['data'][split]
    bank=f9.f0.HELDOUT_COEFF if cfg['coeff']=='HELDOUT' else f9.f0.TRAIN_COEFF
    qs=[]; yh=[]; yl=[]; ws=[]; legal=[]; alias=[]
    for i in range(cfg['count']):
        world_seed=cfg['base']+seed*100003+i*11813
        st,pr,q,hi,lo=f9.f7.sample_world(world_seed,cfg['graphs'],bank,g,condition=True)
        d,r=f9.f0.candidate_neural(g,pr)
        ld=[]; ss=[]
        for mask in range(16):
            nxt,diag=f9.f0.apply_mask(st,pr,d,r,mask)
            ld.append(not (diag.invalid_numeric or diag.opposed_relations))
            ss.append((tuple(np.rint(nxt['stocks']).astype(int).reshape(-1)),tuple(sorted(nxt['relations']))))
        assert ld[hi] and ld[lo]
        qs.append(q); yh.append(hi);yl.append(lo);ws.append(world_seed);legal.append(ld)
        alias.append([ss.count(ss[hi]),ss.count(ss[lo])])
    return {'q':torch.tensor(np.stack(qs)), 'yh':torch.tensor(yh),
            'yl':torch.tensor(yl),'ws':ws,'legal':torch.tensor(legal),
            'alias':torch.tensor(alias)}

@torch.no_grad()
def base_score(f9net,bm,q,f9):
    return f9net(q,f9.baseline(q,bm))[0].detach()

def objective(s,r,yh,yl):
    ce=(F.cross_entropy(s[:,1],yh)+F.cross_entropy(s[:,0],yl))/2
    ii=torch.arange(len(yh))
    margin=(F.softplus(P['training']['pair_margin']-(s[ii,1,yh]-s[ii,1,yl]))+
            F.softplus(P['training']['pair_margin']-(s[ii,0,yl]-s[ii,0,yh]))).mean()/2
    return ce+P['training']['pair_weight']*margin+P['training']['residual_anchor']*r.square().mean()

@torch.no_grad()
def evaluate_known(s,d):
    stats={}
    for mode,yy in [(0,d['yl']),(1,d['yh'])]:
        preds=s[:,mode].argmax(-1)
        ok=preds==yy
        lg=d['legal'].gather(1,preds[:,None]).squeeze(1)
        ranks=1+(s[:,mode,:]>s[:,mode,:].gather(1,yy[:,None])).sum(-1)
        margin=s[:,mode].gather(1,yy[:,None]).squeeze(1)-s[:,mode].masked_fill(F.one_hot(yy,16).bool(),-1e8).max(-1).values
        stats[str(mode)]={'correct':int(ok.sum()),'legal_wrong':int((~ok&lg).sum()),
                          'invalid_wrong':int((~lg).sum()),'top3':int((ranks<=3).sum()),
                          'mean_gold_margin':float(margin.mean()),'n':len(yy)}
    stats['macro']=(stats['0']['correct']+stats['1']['correct'])/(2*len(d['q']))
    stats['ce']=(float(F.cross_entropy(s[:,0],d['yl']))+float(F.cross_entropy(s[:,1],d['yh'])))/2
    return stats

def train(seed):
    assert not (ROOT/'results'/'EXAM_UNLOCKED').exists()
    f10,f9,g,parents,bm,f9net=load_parents(seed)
    tr=data(seed,'train',g,f9);dev=data(seed,'dev',g,f9)
    bt=base_score(f9net,bm,tr['q'],f9);bd=base_score(f9net,bm,dev['q'],f9)
    details={}
    for arm,cls in [('independent',Independent),('cross_mask',CrossMask)]:
        torch.manual_seed(seed+113)
        net=cls()
        opt=torch.optim.AdamW(net.parameters(),lr=P['training']['lr'],weight_decay=P['training']['weight_decay'])
        rg=np.random.default_rng(seed+1903)
        best=(-1,1e12);best_state=None;best_step=None;hist=[]
        for step in range(1,P['training']['steps']+1):
            ix=torch.as_tensor(rg.integers(len(tr['q']),size=P['training']['batch']))
            s,r=net(tr['q'][ix],bt[ix])
            loss=objective(s,r,tr['yh'][ix],tr['yl'][ix])
            opt.zero_grad();loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(),P['training']['clip'])
            opt.step()
            if step in P['training']['dev_steps']:
                with torch.no_grad():
                    ds,_=net(dev['q'],bd)
                    stats=evaluate_known(ds,dev)
                hist.append({'step':step,'dev':stats})
                k=(stats['macro'],-stats['ce'])
                if k>best:best=k;best_step=step;best_state=copy.deepcopy(net.state_dict())
        assert best_state is not None
        cp={'seed':seed,'arm':arm,'selected_step':best_step,'protocol_sha256':SHA,'model':best_state}
        path=ROOT/'checkpoints'/f'{arm}_{seed}.pt';torch.save(cp,path)
        details[arm]={'selected_step':best_step,'dev':hist[[x['step'] for x in hist].index(best_step)]['dev'],
                       'history':hist,'checkpoint_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),
                       'params':sum(p.numel() for p in net.parameters())}
    (ROOT/'results'/f'train_{seed}.json').write_text(json.dumps({'seed':seed,'arms':details,'worlds':tr['ws'][:3],
                'dev_worlds':dev['ws'][:3]},ensure_ascii=False,indent=2)+'\n')
    print('TRAIN',seed,{arm:(d['selected_step'],round(d['dev']['macro'],4)) for arm,d in details.items()},flush=True)
    return details

def load(seed,arm):
    ck=torch.load(ROOT/'checkpoints'/f'{arm}_{seed}.pt',weights_only=True,map_location='cpu')
    assert ck['seed']==seed and ck['protocol_sha256']==SHA and ck['arm']==arm
    net=Independent() if arm=='independent' else CrossMask()
    net.load_state_dict(ck['model']);net.eval()
    return net

@torch.no_grad()
def score_all(q,bm,f9net,f9,nets):
    b=base_score(f9net,bm,q,f9)
    return {'F9-PAIR':b,**{a:net(q,b)[0] for a,net in nets.items()}}

def pick(logits,belief):
    p=logits.softmax(-1)
    return int(((1-belief)*p[0]+belief*p[1]).argmax(-1).item())

def exam(seed):
    assert all((ROOT/'checkpoints'/f'{a}_{sd}.pt').exists() for sd in P['seeds'] for a in P['training']['arms'])
    assert all((ROOT/'results'/f'train_{sd}.json').exists() for sd in P['seeds'])
    (ROOT/'results'/'EXAM_UNLOCKED').write_text('Checkpoints selected on DEV before any F11 EXAM run.\\n')
    f10,f9,g,parents,bm,net9=load_parents(seed)
    nets={a:load(seed,a) for a in P['training']['arms']}
    d=data(seed,'exam',g,f9)
    scorebank=score_all(d['q'],bm,net9,f9,nets)
    f10probe=f10.probe(P['parent_f10'][str(seed)])
    metrics={a:{'known':evaluate_known(sc,d),'active':{'correct':0,'legal_wrong':0,'invalid':0,'n':2*len(d['q'])}} for a,sc in scorebank.items()}
    rows=[]; score_rows=[]
    for i,ws in enumerate(d['ws']):
        st,props,q,hi,lo=f9.f7.sample_world(ws,P['data']['exam']['graphs'],f9.f0.HELDOUT_COEFF,g,condition=True)
        sp=f10.selected_support(seed,ws,g,parents,P['data']['exam']['graphs'],f9.f0.HELDOUT_COEFF,f9)
        for mode,truth in enumerate((lo,hi)):
            bel=float(f10.predict_probe(f10probe,sp['features'][mode])[0])
            rec={'ws':ws,'mode':mode,'true_mask':int(truth),'belief':bel,'alias_count':int(d['alias'][i,mode]),'models':{}}
            for name,scores in scorebank.items():
                l=scores[i]
                pred=pick(l,bel)
                legal=bool(d['legal'][i,pred])
                rec['models'][name]={'active':pred,'known':int(l[mode].argmax()),'legal':legal}
                a=metrics[name]['active']
                a['correct']+=int(pred==truth)
                a['legal_wrong']+=int(pred!=truth and legal)
                a['invalid']+=int(not legal)
            rows.append(rec)
        score_rows.append({k:scores[i].numpy().tolist() for k,scores in scorebank.items()})
    result={'seed':seed,'metrics':metrics,'query_records':rows,
            'world_seeds':d['ws'],'truth_high':d['yh'].tolist(),'truth_low':d['yl'].tolist(),
            'alias':d['alias'].tolist()}
    (ROOT/'results'/f'exam_{seed}.json').write_text(json.dumps(result,indent=2,ensure_ascii=False)+'\n')
    np.savez_compressed(ROOT/'results'/f'exam_scores_{seed}.npz',
       **{k.replace('-','_'):v.numpy() for k,v in scorebank.items()})
    print('EXAM',seed,{a:(m['known']['macro'],m['active']['correct']) for a,m in metrics.items()},flush=True)
    return result

def rollout(seed):
    assert (ROOT/'results'/'EXAM_UNLOCKED').exists()
    f10,f9,g,parents,bm,net9=load_parents(seed)
    nets={a:load(seed,a) for a in P['training']['arms']}
    probe=f10.probe(P['parent_f10'][str(seed)])
    f0=f9.f0;f5=f9.f5
    groups=('ood','familiar','scrambled')
    rows=[]
    for group in groups:
        n=P['rollout'][f'{group}_per_seed']
        graphs=P['data']['exam']['graphs'] if group!='familiar' else P['data']['train']['graphs']
        bank=f0.HELDOUT_COEFF if group!='familiar' else f0.TRAIN_COEFF
        for j in range(n):
            graph=graphs[j%len(graphs)]
            offset={'ood':0,'familiar':10000000,'scrambled':20000000}[group]
            ws=P['rollout']['base']+offset+seed*100003+j*2273
            sp=f10.selected_support(seed,ws,g,parents,graphs,bank,f9)
            nobj=8 if graph=='ladder' else 9 if graph=='triadbridge' else 7
            for pol in ('low','high'):
                mode=int(pol=='high')
                bel=float(f10.predict_probe(probe,sp['features'][mode])[0])
                goldstate=f0.make_initial(ws,nobj,graph)
                variants={name:copy.deepcopy(goldstate) for name in ['F9-PAIR','independent','cross_mask']}
                variants.update({name+'_known':copy.deepcopy(goldstate) for name in ['F9-PAIR','independent','cross_mask']})
                met={name:{'prefix':90,'stop':0,'first_invalid':None,'step_log':[]} for name in variants}
                for t in range(90):
                    tick=(t*37+11)%90 if group=='scrambled' else t
                    proposals=f0.proposals(ws,tick,goldstate['edges'],bank)
                    goldmask=f5.offline_label(goldstate,proposals,pol)
                    gd,gr=f0.gold_deltas(proposals)
                    goldnext,gdiag=f0.apply_mask(goldstate,proposals,gd,gr,goldmask)
                    assert not gdiag.invalid_numeric and not gdiag.opposed_relations
                    deltas,rels=f0.candidate_neural(g,proposals)
                    for name in variants:
                        r=met[name]
                        if r['stop']:continue
                        q,_,_=f5.fx_for(variants[name],proposals,g)
                        logits=score_all(torch.from_numpy(q[None]),bm,net9,f9,nets)
                        pred=pick(logits[name.replace('_known','')][0],float(mode) if name.endswith('_known') else bel)
                        nxt,diag=f0.apply_mask(variants[name],proposals,deltas,rels,pred)
                        valid=not diag.invalid_numeric and not diag.opposed_relations
                        exact=valid and f0.compare_state(nxt,goldnext)
                        if not exact and r['prefix']==90:r['prefix']=t
                        if not valid and not r['stop']:
                            r['stop']=t+1;r['first_invalid']=t+1
                        if valid:variants[name]=nxt
                        r['step_log'].append({'t':t+1,'mask':pred,'truth':int(goldmask),
                                              'exact':bool(exact),'invalid':not valid,
                                              'invalid_numeric':bool(diag.invalid_numeric),
                                              'opposed_relations':bool(diag.opposed_relations)})
                    goldstate=goldnext
                for name,r in met.items():
                    for h in (1,4,16,90):r[f'H{h}']=int(r['prefix']>=h)
                rows.append({'seed':seed,'world_seed':ws,'group':group,'graph':graph,
                             'policy':pol,'belief':bel,'models':met})
        print('ROLLOUT',seed,group,flush=True)
    summary={}
    for group in groups:
        summary[group]={}
        rr=[r for r in rows if r['group']==group]
        for model in rr[0]['models']:
            vv=[r['models'][model] for r in rr]
            summary[group][model]={'n':len(vv),
                 **{f'H{h}':sum(z[f'H{h}'] for z in vv) for h in (1,4,16,90)},
                 'stops':sum(bool(z['stop']) for z in vv)}
    result={'seed':seed,'summary':summary,'rows':rows}
    (ROOT/'results'/f'rollout_{seed}.json').write_text(json.dumps(result,indent=2,ensure_ascii=False)+'\n')
    return result

def selftest():
    f10,f9,g,parents,bm,net9=load_parents(P['seeds'][0])
    torch.manual_seed(123)
    q=torch.randn(3,16,122)
    b=torch.randn(3,2,16)
    prm=torch.as_tensor([6,1,9,0,15,4,11,2,8,3,12,5,7,10,14,13])
    for cl in (Independent,CrossMask):
        n=cl()
        s,_=n(q,b);t,_=n(q[:,prm],b[:,:,prm])
        assert torch.allclose(s[:,:,prm],t,rtol=1e-5,atol=1e-5)
        assert torch.allclose(s,b)
    d=data(821,'dev',g,f9)
    assert d['q'].shape[1:] == (16,122)
    assert not (d['alias']==0).any()
    print('SELFTEST OK; all models zero-initialize exactly F9; candidate permutation equivariant')

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('command',choices=['selftest','train','exam','rollout'])
    parser.add_argument('--seed',type=int,default=821)
    a=parser.parse_args()
    if a.command=='selftest':selftest()
    else:{'train':train,'exam':exam,'rollout':rollout}[a.command](a.seed)
if __name__=='__main__':main()
