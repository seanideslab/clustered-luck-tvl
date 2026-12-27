"""Run inside this directory. No network access required."""
from pathlib import Path
import json,csv,sys
from multiprocessing import Pool
import numpy as np
from scipy.stats import t
import replay as m
from tvl_spectral_check import predict, fano
def rows(name):
    return json.loads(Path('results/'+name+'.json').read_text())
def save(name, records):
    with open(name+'.csv','w',newline='') as out:
        w=csv.DictWriter(out,fieldnames=list(records[0]))
        w.writeheader()
        w.writerows(records)
def sim(p):
    T,X=m.make_population(100+p,True)
    rules=[m.fixed_exposure_value(T,X,False).argmax(0),np.where(m.expected_drift(T,X,False)>0,m.SEEK,m.AVOID)]
    vals=[]
    for i in range(30):
        c=m.record_contacts(np.random.default_rng([11,p,i]))
        sh=m.shuffle_steps(c[0],c[1],np.random.default_rng([13,p,i]))
        u=[]
        for steps in (c[0],sh):
            for j,best in enumerate(rules):
                for fn in (lambda t,last:best,lambda t,last:np.array(m.MEMORY_RULES['retreat'])[last]):
                    u.append(m.play((steps,)+c[1:],T,X,False,fn,cost=(j==0))[0].mean())
        vals.append(u)
    return dict(pop=p,**dict(zip([a+'_'+b+'_'+c for a in ('true','shuffled') for b in ('on','off') for c in ('trait','retreat')],np.mean(vals,0))))
def ci(x):
    x=np.array(x)
    h=t.ppf(.975,len(x)-1)*x.std(ddof=1)/np.sqrt(len(x))
    return dict(mean=x.mean(),lo=x.mean()-h,hi=x.mean()+h)
if __name__=='__main__':
    with Pool(3) as pool: replay=pool.map(sim,range(20))
    save('recovery',replay)
    data=rows('memory')
    summary=[]
    for world,rule in [('symmetric','retreat'),('TvL-W','retreat'),('TvL','advance')]:
        b=sorted([r for r in data if r['step']==2 and r['world']==world],key=lambda r:r['population'])
        assert len(b)==20
        gains=[]
        for order in ['true','shuffled']:
            if world=='TvL-W':
                for j in ['trait','retreat']:
                    np.testing.assert_allclose([r[order][j] for r in b],[r[order+'_on_'+j] for r in replay],rtol=0,atol=1e-10)
            gains.append(np.array([r[order][rule]-r[order]['trait'] for r in b]))
            summary.append(dict(world=world,contrast=order,**ci(gains[-1])))
        summary.append(dict(world=world,contrast='difference',**ci(gains[0]-gains[1])))
    for order in ['true','shuffled']:
        on,off=[np.array([r[order+'_'+v+'_retreat']-r[order+'_'+v+'_trait'] for r in replay]) for v in ['on','off']]
        for label,x in [('off',off),('on_minus_off',on-off)]:
            summary.append(dict(world='TvL-W',contrast=order+'_'+label,**ci(x)))
    save('paired',summary)
    trials=[]
    for r in rows('variance_law'):
        d=0 if r['scattered'] else r['step']
        F=next(s['fano'] for s in rows('spectral') if s['step']==d)
        v=predict(F,r['n_events'],0)[0]
        trials.append(dict(events=r['n_events'],d=d,theory=v,simulation=r['variance_simulated'],percent_error=100*(v/r['variance_simulated']-1)))
    save('variance_check',trials)
    save('convergence',[dict(d=d,cutoff=k,F=fano(d,k)) for d in [.5,2,8] for k in [1000,2500,5000]])
