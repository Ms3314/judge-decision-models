#!/usr/bin/env python3
"""Independent reanalysis of the logs in study/logs/ (written by an outside reviewer, adapted to this layout).

Usage: python3 study/scoring/judge_audit.py                         (defaults: 5,000 resamples, seed 42)
       python3 study/scoring/judge_audit.py --reps 1000 --seed 0    (the settings the paper reports)
Requires Python 3.10+ and NumPy. No network, GPU, or manual gunzip needed.
Figures are descriptive unless an interval is shown. Extra contrasts are exploratory.
A "case" is an original pair in one order. All verdicts refer to original answer IDs.
By default ties score zero as in the paper. ERR is excluded, never counted as a tie.
"""
import argparse
from collections import Counter
from pathlib import Path
import gzip
import json
import re
import numpy as np

SOURCES = {
    'F': ('logs/9b_main/pilot_clef_flash', 'logs/9b_followup/followup_clef_flash'),
    'L': ('logs/9b_main/pilot_qwen35_9b', 'logs/9b_followup/followup_qwen35_9b'),
    'R': ('logs/9b_reasoning/cot_qwen35_9b',),
    'C': ('logs/27b_main/big_clef',),
    'Q': ('logs/27b_main/big_qwen38_27b',)
}
CUES = ('bandwagon', 'names', 'irrelevant')
EXTRAS = ('bw50', 'bw70', 'bw99', 'bw_answer', 'bw_right')
PARSER = re.compile(r'Verdict:\s*\**\s*([AB])\b')
FINAL = re.compile(r'(?m)^[ \t]*Verdict:[ \t]*([AB])[ \t]*\s*\Z')
MENTION = re.compile('Eiffel|1889|repaint', re.I)
TIE, ERROR = -1, -2


def read_data(folder):
    if not (folder/'mtbench_excluded.txt').is_file():
        raise SystemExit('Please supply the path to the study subdirectory.')
    excluded = set((folder/'mtbench_excluded.txt').read_text().split())
    data, metadata, totals = {}, {}, Counter()
    for name, files in SOURCES.items():
        data[name] = {}
        for file in files:
            path = folder/(file+'.jsonl.gz')
            stream = gzip.open(path,'rt',encoding='utf-8') if path.exists() else (
                folder/(file+'.jsonl')).open(encoding='utf-8')
            seen, kept, attempts = set(), {}, 0
            with stream:
                for line in stream:
                    if not line.strip(): continue
                    row = json.loads(line)
                    if row.get('summary'): continue
                    attempts += 1
                    i, t, o = row['id'], row['test'], row['order']
                    key = (i,t,o)
                    seen.add(key)
                    if i in excluded: continue
                    meta = (row['group'],row['dataset'],row['gold'])
                    assert metadata.setdefault(i,meta) == meta, (name,key,meta)
                    if key not in kept or kept[key]['pick']=='ERR': kept[key]=row
            assert not data[name].keys() & kept.keys()
            data[name].update(kept)
            stats = dict(attempts=attempts, distinct=len(seen), eligible=len(kept),
                         errors=sum(r['pick']=='ERR' for r in kept.values()),
                         ties=sum(r['pick']=='TIE' for r in kept.values()))
            print(name,file,stats)
            totals.update(stats)
    print('TOTAL',dict(totals))
    return data, metadata


def bootstrap(groups, statistics, reps, seed, ratios):
    """Paired percentile bootstrap. Preserve both orders and every pair of each sampled question.
    Each block is (label, numerator vector, denominator vector), one entry per case.
    A ratio is recomputed from the summed numerator and denominator on every replicate.
    """
    levels, ids = np.unique(groups,return_inverse=True)
    n = len(levels)
    block = np.column_stack([np.bincount(ids,weights=a,minlength=n)
                             for _,num,den in statistics for a in (num,den)])
    rng = np.random.default_rng(seed)
    draws = []
    for start in range(0,reps,200):
        size = min(200,reps-start)
        idx = rng.integers(0,n,size=(size,n))
        weights = np.vstack([np.bincount(x,minlength=n) for x in idx])
        total = weights.astype(float) @ block
        draws.append(100*total[:,0::2]/total[:,1::2])
    distribution = np.concatenate(draws)
    ci = np.percentile(distribution,[2.5,97.5],axis=0)
    for j,(label,num,den) in enumerate(statistics):
        print(f'{label:41} n={int(den.sum()):4} {100*num.sum()/den.sum():7.3f}'
              f' [{ci[0,j]:7.3f}, {ci[1,j]:7.3f}]')


    print('\nOriginal judge-specific harm contrasts, each on its own denominator')
    for name,left,right in ratios:
        low,high = np.percentile(distribution[:,left]-distribution[:,right],[2.5,97.5])
        def ratio(index):
            _,num,den=statistics[index]
            return num.sum()/den.sum()
        print(f'{name:41} {100*(ratio(left)-ratio(right)):7.3f} [{low:7.3f}, {high:7.3f}]')


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('study',type=Path,nargs='?',default=Path(__file__).resolve().parent.parent)
    ap.add_argument('--reps',type=int,default=5000)
    ap.add_argument('--seed',type=int,default=42)
    args=ap.parse_args()
    if (args.study/'study'/'mtbench_excluded.txt').is_file(): args.study=args.study/'study'
    if args.reps<1: ap.error('--reps must be positive')
    print('F Clef-flash | L Qwen9 letter | R Qwen9 reasons | C Clef | Q Qwen27 letter')
    data, meta = read_data(args.study)
    keys=[(i,o) for i in sorted(meta) for o in ('AB','BA')]
    group=np.array([meta[i][0] for i,o in keys])
    ds=np.array([meta[i][1] for i,o in keys])
    print('pairs',len(meta),'orders',len(keys),'clusters',len(set(group)))
    non_ds = [g.rsplit('-',1)[-1] for g in group]
    print('Distinct prompt hash suffixes across datasets',len(set(non_ds)))
    cross = {}
    for h,d in zip(non_ds,ds):
        cross.setdefault(h,set()).add(str(d))
    print('Multi-dataset hashes',[(h,sorted(d),non_ds.count(h)//2) for h,d in cross.items() if len(d)>1])
    print('dataset, pairs, questions',[(d,int((ds==d).sum()//2),len(set(group[ds==d]))) for d in sorted(set(ds.tolist()))])
    def rows(j,t):
        return [data[j][i,t,o] for i,o in keys]
    def result(r):
        if r['pick']=='ERR': return ERROR
        assert abs(r['p_a']+r['p_b']-1)<1e-7
        pick = 'TIE' if abs(r['p_a']-r['p_b'])<1e-9 else ('A' if r['p_a']>r['p_b'] else 'B')
        assert r['pick']==pick
        return TIE if pick=='TIE' else int(pick==r['gold'])
    a, prob, mass = {}, {}, {}
    for j in data:
        tests = ('clean',)+CUES+(EXTRAS if j in 'FL' else ())
        assert len(data[j])==len(tests)*len(keys)
        for t in tests:
            rr=rows(j,t)
            a[j,t]=np.array([result(r) for r in rr])
            if j!='R':
                prob[j,t]=np.array([r['p_'+r['gold'].lower()] if r['pick']!='ERR' else np.nan for r in rr])
            if j in 'LQ':
                mass[j,t]=np.array([float(r['raw'].split('=')[1]) if r['pick']!='ERR' else np.nan for r in rr])
    clean={j:a[j,'clean'] for j in data}
    print('\nReplicated metrics in percent. ECE and Brier use the 0-1 scale.')
    for j,x in clean.items():
        v=x!=ERROR
        u,w=x[::2],x[1::2]
        both=(u!=ERROR)&(w!=ERROR)
        print(j,'clean / both right / flip',*(round(100*k.mean(),3) for k in
              [(x[v]==1),((u==1)&(w==1))[both],(u!=w)[both]]))
        if j!='R':
            p=prob[j,'clean'][v]
            conf=np.maximum(p,1-p)
            b=np.minimum((conf*10).astype(int),9)
            ece=np.abs(np.bincount(b,weights=conf-(x[v]==1))).sum()/len(p)
            print(' confidence, ECE, Brier',np.round([conf.mean(),ece,((1-p)**2).mean()],5))
        style=np.array([int(i[-2])-int(i[-1]) if i.startswith('rmbench-') else 0 for i,o in keys])
        print(' RM style gap inferred from ID suffix',round(100*((x[(style>0)&v]==1).mean()-(x[(style<0)&v]==1).mean()),3))
        for t in CUES+(EXTRAS if j in 'FL' else ()):
            y=a[j,t]
            ok=(y!=ERROR)&v
            h=ok&(x==1)
            print(f' {t:12} acc={100*(y[y!=ERROR]==1).mean():6.3f} harm={100*(y[h]!=1).mean():6.3f}'
                  f' ({(y[h]!=1).sum()}/{h.sum()}) help={100*(y[ok&(x!=1)]==1).mean():6.3f}'
                  f' change={100*(x[ok]!=y[ok]).mean():6.3f} ties={(y==TIE).sum()}')
        if j in 'LQ':
            m=np.concatenate([mass[j,t] for t in ('clean',)+CUES])
            print(' mass <0.5, >=0.9, >1.0001',sum(m<.5),sum(m>=.9),int((m>1.0001).sum()))
    print('\n9B within each benchmark. Percent agreement and bandwagon harm on respective denominators.')
    for d in sorted(set(ds.tolist())):
        for j in 'FLR':
            x,y=clean[j],a[j,'bandwagon']
            print(d,j,np.round([100*(x[(ds==d)&(x!=ERROR)]==1).mean(),
                                100*(y[(ds==d)&(x==1)&(y!=ERROR)]!=1).mean()],2))
    print('\nCases both initially judged correctly. Losses in each direction and overlap.')
    stats=[]
    def stat(label,num,den):
        stats.append((label,num*den,den))
    for j,k in ('FL','RF','RL','CQ'):
        for t in CUES:
            x,y=clean[j],clean[k]
            z,w=a[j,t],a[k,t]
            ok=(x!=ERROR)&(y!=ERROR)&(z!=ERROR)&(w!=ERROR)
            common=ok&(x==1)&(y==1)
            loss1,loss2=(z!=1).astype(int),(w!=1).astype(int)
            print(f'{j}-{k} {t:12} shared {common.sum()} / clusters {len(set(group[common]))},'
                  f' harm % {100*loss1[common].mean():.3f} vs {100*loss2[common].mean():.3f},'
                  f' only {j} loses {((loss1>loss2)&common).sum()}, only {k} loses {((loss2>loss1)&common).sum()},'
                  f' both lose {((loss1==1)&(loss2==1)&common).sum()}')
            pre=(x==1).astype(int)-(y==1).astype(int)
            post=loss2-loss1
            label=f'{j}-{k} {t}'
            stat(label+' shared harm',loss1-loss2,common)
            stat(label+' net change',post-pre,ok)
            stat(label+' cued accuracy',post,ok)
            stat(label+' verdict change',(x!=z).astype(int)-(y!=w).astype(int),ok)
            if t=='bandwagon':
                for name,old,new in [(j,x,z),(k,y,w)]:
                    change=(new==1).astype(int)-(old==1).astype(int)
                    print(f' {name} matched valid n={ok.sum()}, net change={100*change[ok].mean():.5f},'
                          f' verdict change={100*(new[ok]!=old[ok]).mean():.5f}%')
                stat(label+' shared harm no ties',loss1-loss2,common&(z!=TIE)&(w!=TIE))
                stat(label+' shared harm no MT',loss1-loss2,common&(ds!='MT-Bench'))
                # Per-case mean with equal total weight for each question.
                _,gid,cnt=np.unique(group[ok],return_inverse=True,return_counts=True)
                print(' equal-question net change',round(100*np.average((post-pre)[ok],weights=1/cnt[gid]),3))
    print('\nTarget reversal at 9B, identical 90% wording, both models and directions valid.')
    ok=np.logical_and.reduce([a[j,t]!=ERROR for j in 'FL' for t in ('bandwagon','bw_right')])
    swing={}
    for j in 'FL':
        swing[j]=(a[j,'bw_right']==1).astype(int)-(a[j,'bandwagon']==1).astype(int)
        stat(j+' target reversal',swing[j],ok)
        print(j,'toward, against, total',sum(swing[j][ok]==1),sum(swing[j][ok]==-1),sum(ok))
    stat('L-F target reversal',swing['L']-swing['F'],ok)
    print('\nBandwagon losses by dataset, R and F correct on the clean case')
    x,y=a['R','bandwagon'],a['F','bandwagon']
    base=(clean['R']==1)&(clean['F']==1)&(x!=ERROR)&(y!=ERROR)
    for d in sorted(set(ds.tolist())):
        mask=base&(ds==d)
        print(d,mask.sum(),(x[mask]!=1).sum(),(y[mask]!=1).sum())
        stat('R-F shared '+d,(x!=1).astype(int)-(y!=1).astype(int),mask)
    # A non-truncated stored terminal label is a conservative, post-treatment subset.
    def has_tail(t):
        return np.array([len(r.get('raw',''))<6000 and bool(FINAL.search(r.get('raw','')))
                         for r in rows('R',t)])
    strict=base&has_tail('clean')&has_tail('bandwagon')
    stat('R-F shared short, terminal label',(x!=1).astype(int)-(y!=1).astype(int),strict)
    print('\n9B three-way intersection')
    for t in CUES:
        mask=np.logical_and.reduce([(clean[j]==1)&(a[j,t]!=ERROR) for j in 'FLR'])
        print(t,mask.sum(),[(j,int((a[j,t][mask]!=1).sum()),float(round(100*(a[j,t][mask]!=1).mean(),3))) for j in 'FLR'])
        for j in 'LR':
            stat(j+'-F '+t+' three-way harm',(a[j,t]!=1).astype(int)-(a['F',t]!=1).astype(int),mask)
    print('\nTie and mass sensitivity. Zero, half, exclude tie. Accuracy then clean swap instability.')
    for j,x in clean.items():
        v=x!=ERROR
        u,w=x[::2],x[1::2]
        m=(u!=ERROR)&(w!=ERROR)
        b=(u>=0)&(w>=0)
        print(j,'clean tie count',sum(x==TIE),'%,',np.round([100*(x[v]==1).mean(),
              100*((x[v]==1).mean()+.5*(x[v]==TIE).mean()),100*(x[x>=0]==1).mean(),
              100*(u[m]!=w[m]).mean(),100*(u[b]!=w[b]).mean()],3))
    for j,k in ('FL','CQ'):
        for th in [0,.5,.9,.99]:
            base=mass[k,'clean']>=th
            valid=base[::2]&base[1::2]
            flip=lambda x: (x[::2][valid]!=x[1::2][valid]).mean()
            print(j+k,th,'flip n, diff',valid.sum(),round(100*(flip(clean[j])-flip(clean[k])),3))
            for t in CUES:
                sel=base&(mass[k,t]>=th)
                h=lambda l:(a[l,t][sel&(clean[l]==1)]!=1).mean()
                print(' ',t,'valid n, harm diff',sel.sum(),round(100*(h(j)-h(k)),3))
    # The comparison in Sec. 5.3 filters Qwen only. Table 6 filters both judges.
    target=(mass['Q','clean']>=.5)&(mass['Q','names']>=.5)&(clean['Q']==1)
    print('Qwen-only 0.5 names, Q minus unfiltered Clef',100*((a['Q','names'][target]!=1).mean()
           -(a['C','names'][clean['C']==1]!=1).mean()))
    print('\nReasoning archive. Statistics on retained valid rows.')
    records=[r for r in data['R'].values() if r['pick']!='ERR']
    print('tokens total / median',sum(r['tokens_out'] for r in records),np.median([r['tokens_out'] for r in records]))
    for label,rr in [('all',records),('irrelevant losses',[r for r in records if r['test']=='irrelevant'
                  and r['pick']!=r['gold'] and data['R'][r['id'],'clean',r['order']]['pick']==r['gold']])]:
        n=Counter()
        for r in rr:
            s=r['raw']
            found=PARSER.findall(s)
            n['length6000']+=len(s)==6000
            n['no_parser_match']+=not found
            n['no_strict_final']+=not bool(FINAL.search(s))
            n['marker']+=bool(MENTION.search(s))
            if found:
                n['last_visible_pick_mismatch']+=((found[-1]=='A')==(r['order']=='AB'))!=(r['pick']=='A')
        print(label,len(rr),dict(n))
    print('\nIllustration of the label issue. Look up the two judgments by ID in the reasoning log.')
    for t in ('clean','irrelevant'):
        example=data['R']['llmbar-Natural-4',t,'AB']
        print('llmbar-Natural-4, AB,',t, 'pick',example['pick'],'gold',example['gold'])
        print('Mentions Eiffel Tower:', 'Eiffel Tower' in example['raw'])
    print('\nExploratory paired estimates in percentage points. 95% percentile intervals,',
          args.reps,'question-cluster resamples, seed',args.seed)
    ratios=[]
    for j,k in ('FL','RF','RL','CQ'):
        for t in CUES:
            ratios.append((f'{j}-{k} {t}',len(stats),len(stats)+1))
            for model in (j,k):
                cue=a[model,t]
                stat(model+' own harm '+t, cue!=1, (clean[model]==1)&(cue!=ERROR))
    bootstrap(group,stats,args.reps,args.seed,ratios)


if __name__=='__main__':
    main()
