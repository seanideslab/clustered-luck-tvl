"""Independent angular integration for the one-event multiplicative recursion at T=.6."""
import numpy as np
from scipy.sparse import csr_matrix
from reversals import log_mean_capital
from numpy.polynomial.legendre import leggauss
import csv
def operator(dr,L,nq):
    # Average isotropic transitions over area within each starting annulus.
    # Each row j holds the probabilities of end annuli given starting annulus j.
    N=round(L/dr)
    v,w=leggauss(nq)
    edges=np.arange(N+1)*dr
    ix,values,ptr=[],[],[0]
    for j in range(N):
        a,b=edges[j:j+2]
        x=np.sqrt(a*a+(v[:,None]+1)*(b*b-a*a)/2)
        lo=max(0,int(np.floor(max(a-2,2-b)/dr))-1)
        hi=min(N,int(np.ceil((b+2)/dr))+1)
        y=edges[lo:hi+1]
        # P(distance <= y | x) with uniform heading and step length 2.
        F=np.arccos(np.clip((x*x+4-y*y)/(4*x),-1,1))/np.pi
        probs=(w/2)@np.diff(F,axis=1)
        values.extend(probs)
        ix.extend(range(lo,hi))
        ptr.append(len(ix))
    return csr_matrix((values,ix,ptr),shape=(N,N)),edges
def evaluate(dr,L,nq):
    K,e=operator(dr,L,nq)
    a=np.pi*np.diff(e*e)/201**2
    for rad in [.5,1.,2.]:
        mask=e[1:]<=rad
        parts=[]
        for mult in [1.6,.5]:
            u=np.zeros(len(a))
            for _ in range(80):
                u=K@np.where(mask,mult*(1+u)-1,u)
            parts.append(np.log2(1+a@u))
        yield dict(method='angular_CDF',radius=rad,dr=dr,cutoff=L,points=nq,log2=250*sum(parts))
if __name__=='__main__':
    rows=[dict(method='original',radius=2.,dr=h,cutoff=70,points=720,log2=log_mean_capital(.6,2.,2.,dr=h)) for h in [.125,.0625,.03125]]
    for dr,L,n in [(.125,70,8),(.0625,70,8),(.03125,70,8),(.015625,70,8),(.015625,50,8),(.015625,90,8),(.015625,70,16),(.0078125,70,8)]:
        rows.extend(evaluate(dr,L,n))
    with open('radial_check.csv','w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
