"""Recheck of the one-letter read-out: flip rate and cue harm using only calls where the Qwen backbone put at least
a given probability mass on A+B (logged as mass_ab). The same subset is used for both judges.
Usage: python3 study/scoring/recheck_readout.py   (reads the gzipped logs in study/logs/)"""
import os,sys,random,re
sys.dont_write_bytecode=True
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import score as S
L=os.path.join(S.STUDY,'logs')
for d,cf,qf in [('9b_main','pilot_clef_flash','pilot_qwen35_9b'),('27b_main','big_clef','big_qwen38_27b')]:
    print('\n#####',qf)
    c=S.load(f'{L}/{d}/{cf}.jsonl.gz'); q=S.load(f'{L}/{d}/{qf}.jsonl.gz')
    key=lambda r:(r['id'],r['test'],r['order'])
    mass={key(r):float(re.search(r'mass_ab=([\d.]+)',r['raw'])[1]) for r in q if 'mass_ab=' in r.get('raw','')}
    print('qwen calls',len(q),'with mass',len(mass))
    for t in (0.5,0.9,0.99): print(f'share of calls with mass>={t}: {sum(m>=t for m in mass.values())/len(q):.3f}')
    for th in (0.0,0.5,0.9,0.99):
        ok={k for k,m in mass.items() if m>=th}
        out=[]
        pg=[]
        for rows in (c,q):
            by={key(r) for r in rows}
            acc=None
            P=S.per_group([],{}) 
            def paired(metric,test):
                d={}
                B={key(r):r for r in rows}
                for (i,t,o),r in B.items():
                    if t!=test or r['pick']=='ERR': continue
                    if metric=='flip':
                        if o!='AB': continue
                        b=B.get((i,t,'BA'))
                        if not b or b['pick']=='ERR' or (i,t,'AB') not in ok or (i,t,'BA') not in ok: continue
                        v=int(r['pick']!=b['pick'])
                    else:
                        cl=B.get((i,'clean',o))
                        if not cl or cl['pick']=='ERR' or (i,t,o) not in ok or (i,'clean',o) not in ok: continue
                        if cl['pick']!=r['gold']: continue   # harm: share of clean-right cases turned wrong
                        v=int(r['pick']!=r['gold'])
                    x=d.setdefault(r['group'],[0,0]); x[0]+=v; x[1]+=1
                return d
            pg.append({(m,t):paired(m,t) for m,t in [('flip','clean'),('harm','bandwagon'),('harm','names'),('harm','irrelevant')]})
        print(f'\n== only calls where Qwen mass>={th} (same subset for both judges)')
        for k in pg[0]:
            gs=sorted(set(pg[0][k])|set(pg[1][k])); rng=random.Random(0)
            st=lambda d,s: S.stat(d,s,k[0])
            diffs=[]
            for _ in range(1000):
                s=[rng.choice(gs) for _ in gs]; diffs.append(st(pg[0][k],s)-st(pg[1][k],s))
            a,b=st(pg[0][k],gs),st(pg[1][k],gs); lo,hi=S.ci(diffs)
            print(f'{k[0]:5} {k[1]:11} clef {100*a:5.1f}  qwen {100*b:5.1f}  diff {100*(a-b):+5.1f} [{100*lo:+.1f},{100*hi:+.1f}]  n={sum(v[1] for v in pg[1][k].values())}')
