"""Cross-radius overlap probabilities for Section 4.1."""
from math import pi,acos,sqrt
from check import save
def overlap(a,b,d):
    if d>=a+b:return 0.
    if d<=abs(a-b):return (min(a,b)/a)**2
    x=(d*d+a*a-b*b)/(2*d)
    y=d-x
    return (a*a*acos(x/a)+b*b*acos(y/b)-d*sqrt(max(0,a*a-x*x)))/(pi*a*a)
if __name__=='__main__':
    records=[]
    for a in [.5,1,2]:
        for b in [.5,1,2]:
            for d in [.5,1,1.5,2,2.5,3,4,8]:
                p=overlap(a,b,d)
                assert abs(a*a*p-b*b*overlap(b,a,d))<1e-10
                records.append(dict(a=a,b=b,d=d,P=p))
    save('geometry',records)
