"""Replicate Table 6 and paired downside checks from the same 20 population seeds."""
import csv,json
from multiprocessing import Pool
import numpy as np
from scipy.stats import t
from extra import timed_retreat,BANDS,SEEK,make_population,memory

def simulate(p, fresh=False):
    T,X=make_population((5000 if fresh else 100)+p,False)
    best=memory.fixed_exposure_value(T,X,True).argmax(0)
    seek=np.full(len(T),SEEK)
    choices={'trait':(best,0),'retreat 1':(seek,1),'retreat 9':(seek,9),'hybrid 1':(best,1),'hybrid 9':(best,9)}
    if fresh: choices={k:choices[k] for k in ("trait","retreat 9")}
    gains={name:[] for name in choices}
    for i in range(30):
        paths=memory.record_contacts(np.random.default_rng([21 if fresh else 11,p,i]),step_length=2.)
        for name,(base,h) in choices.items():
            gains[name].append(memory.play(paths,T,X,True,timed_retreat(base,h))[0])
    labels=np.digitize(T,BANDS)
    out=[]
    for name,g in gains.items():
        for k,band in enumerate(('low','middle','high','all')):
            x=np.asarray(g)[:,labels==k] if k<3 else np.asarray(g)
            out.append(dict(pop=p,rule=name,band=band,n=x.size,mean=x.mean(),sd=x.std(),loss=(x<0).mean(),q05=np.quantile(x,.05),severe=(x<=-3).mean(),unchanged=(x==0).mean(),gain=(x>0).mean(),large_gain=(x>=3).mean()))
    return out

def save(file,rows):
    with open(file,'w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

def summarize(data,prefix):
    save(prefix+'_populations.csv',data)
    results=[]
    for b in ['low','middle','high','all']:
        for m in ['mean','sd','loss','q05','severe','unchanged','gain','large_gain']:
            by={r:np.array([x[m] for x in data if x['rule']==r and x['band']==b]) for r in ['trait','retreat 9']}
            a,z=by.values()
            delta=z-a
            err=t.ppf(.975,19)*delta.std(ddof=1)/np.sqrt(20)
            results.append(dict(band=b,metric=m,trait=a.mean(),retreat9=z.mean(),delta=delta.mean(),lo=delta.mean()-err,hi=delta.mean()+err))
    save(prefix+'_contrasts.csv',results)

if __name__=='__main__':
    with Pool(3) as pool: data=sum(pool.map(simulate,range(20)),[])
    archive={r['population']:r['rules'] for r in json.load(open('results/talent_bands.json')) if r['world']=='symmetric' and r['step']==2}
    for x in data:
        for m in ['mean','sd']:
            assert abs(archive[x['pop']][x['rule']][x['band']][m]-x[m])<1e-9
    summarize(data,'risk')

    with Pool(3) as pool:
        fresh=sum(pool.starmap(simulate,[(p,True) for p in range(20)]),[])
    baseline={r['population']:r['advantage'][r['durations'].index(9)] for r in json.load(open('results/fresh_durations.json')) if r['step']==2}
    for p in range(20):
        scores={r['rule']:r['mean'] for r in fresh if r['pop']==p and r['band']=='all'}
        assert abs(scores['retreat 9']-scores['trait']-baseline[p])<1e-9
    summarize(fresh,'fresh_risk')
