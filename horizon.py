"""Duration of response to the most recent trigger. Counter resets on a fresh trigger."""
import numpy as np
import replay as m
from check import rows,ci,save,Pool
def simulate(p):
    vals={}
    for i in range(30):
        contacts=m.record_contacts(np.random.default_rng([11,p,i]))
        for wi,(world,(traits,sym)) in enumerate(m.WORLDS.items()):
            talent,X=m.make_population(100+p,traits)
            best=m.fixed_exposure_value(talent,X,sym).argmax(0)
            def run(fn): return m.play(contacts,talent,X,sym,fn)
            base=run(lambda t,last:best)[0].mean()
            advance=world=='TvL'
            for h in (1,2,5,10):
                timer=np.zeros(1000,int)
                def rule(t,last):
                    timer[:]=np.maximum(0,timer-1)
                    timer[last==(m.GAIN if advance else m.LOSS)]=h
                    return np.where((timer>0)==advance,m.SEEK,m.AVOID)
                gain,actions=run(rule)
                mixed=np.random.default_rng([47,p,i,wi,h]).permuted(actions,axis=0)
                placebo=run(lambda t,last:mixed[t])[0].mean()
                vals.setdefault((world,h),[]).append([gain.mean()-base,gain.mean()-placebo,(actions==m.SEEK).mean()])
    return [dict(pop=p,world=w,h=h,vs_fixed=a,vs_replay=b,seek=c) for (w,h),v in vals.items() for a,b,c in [np.mean(v,axis=0)]]
if __name__=='__main__':
    with Pool(3) as pool: data=sum(pool.map(simulate,range(20)),[])
    save('duration',data)
    summary=[]
    for w in m.WORLDS:
        for h in (1,2,5,10):
            s=[x for x in data if x['world']==w and x['h']==h]
            vals=np.array([x['vs_fixed'] for x in s])
            if h==1:
                baseline=vals
                rule='advance' if w=='TvL' else 'retreat'
                ref=sorted((r for r in rows('memory') if r['world']==w and r['step']==2),key=lambda r:r['population'])
                np.testing.assert_allclose(vals,[r['true'][rule]-r['true']['trait'] for r in ref],atol=1e-10,rtol=0)
            for name,a in [('vs_fixed',vals),('vs_one',vals-baseline),('vs_replay',[x['vs_replay'] for x in s]),('seek',[x['seek'] for x in s])]:
                summary.append(dict(world=w,h=h,effect=name,**ci(a)))
    save('duration_summary',summary)
