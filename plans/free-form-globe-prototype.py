# A prototype of plans/free-form-globe.md section 5: a globe's cells by a wanted size, and how even they come out. CPU only, under a minute.
#   python free-form-globe-prototype.py <growth, km a km> <largest cell, km> <out.npz> <rounds at each halving> <radius of the regular patch, km>
#   python free-form-globe-prototype.py 0.02 100 grid.npz 200,80,25,8 420     (the grid of 255,183 cells)
# Needs numpy, scipy and psutil.
import numpy as np, time, sys, psutil
psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
from scipy.spatial import ConvexHull
R=6371.22; D=np.pi/180
g=float(sys.argv[1]); far=float(sys.argv[2]); out=sys.argv[3]; its=[int(x) for x in sys.argv[4].split(',')]
at=lambda lo,la:np.array([np.cos(la*D)*np.cos(lo*D),np.cos(la*D)*np.sin(lo*D),np.sin(la*D)])
sd=at(-117.161,32.716); pc=at(-163,40); pn=np.array([0,0,1.])-pc[2]*pc; pn/=np.linalg.norm(pn); pe=np.cross(pn,pc)
def size(p):
    r=R*np.arccos(np.clip(p@sd,-1,1)); a=2.5+g*np.maximum(0,r-350)
    th=R*np.arccos(np.clip(p@pc,-1,1)); x,y=p@pe,p@pn; l=np.hypot(x,y)+1e-12; k=th*np.hypot(x/l/3500,y/l/1700)
    b=20+g*np.maximum(0,(k-1))*th/np.maximum(k,1e-9)
    return np.minimum(far,np.minimum(a,b))
rng=np.random.default_rng(1)
def disc(r0,r1):
    c=rng.uniform(np.cos(r1/R),np.cos(r0/R),1000000); a=rng.uniform(0,2*np.pi,1000000); e1=np.cross(sd,[0,0,1.]); e1/=np.linalg.norm(e1); e2=np.cross(sd,e1); s=np.sqrt(1-c*c)
    p=c[:,None]*sd+s[:,None]*(np.cos(a)[:,None]*e1+np.sin(a)[:,None]*e2); return p,2*np.pi*R*R*(np.cos(r0/R)-np.cos(r1/R))
tot=0
rs=[0,350,1000,1500,3000,np.pi*R*0.999999]; parts=[]
for r0,r1 in zip(rs,rs[1:]):
    p,A=disc(r0,r1); parts.append((p,A,(A/(np.sqrt(3)/2*size(p)**2)).mean()))
N=sum(x[2] for x in parts); print('cells wanted',round(N),'by ring',[(round(b),round(x[2])) for b,x in zip(rs[1:],parts)],flush=True)
n0=round(N/4**(len(its)-1)); X=[]
for p,A,c in parts:
    w=size(p)**-2.; X.append(p[rng.choice(len(p),max(1,round(n0*c/N)),p=w/w.sum(),replace=False)])
X=np.concatenate(X); t0=time.time()
# the core: a regular patch, which halving keeps regular, and which the relaxing leaves alone
RC=float(sys.argv[5]); s0=2.5*2**(len(its)-1); e1=np.cross([0,0,1.],sd); e1/=np.linalg.norm(e1); e2=np.cross(sd,e1); m=int(RC/s0)+3
i,j=np.meshgrid(np.arange(-2*m,2*m+1),np.arange(-2*m,2*m+1)); x=s0*(i+.5*j).ravel(); y=s0*(np.sqrt(3)/2*j).ravel(); k=np.hypot(x,y)<=RC; x,y=x[k],y[k]; h=np.hypot(x,y)+1e-9
core=np.cos(h/R)[:,None]*sd+(np.sin(h/R)/h)[:,None]*(x[:,None]*e1+y[:,None]*e2)
X=X[R*np.arccos(np.clip(X@sd,-1,1))>RC+.5*s0]; X=np.concatenate([core,X]); held=np.arange(len(X))<len(core)
def tri(X):
    T=ConvexHull(X).simplices; v=np.einsum('ij,ij->i',np.cross(X[T[:,1]]-X[T[:,0]],X[T[:,2]]-X[T[:,0]]),X[T[:,0]]); T[v<0]=T[v<0][:,::-1]; return T
def edges(T): e=np.sort(np.concatenate([T[:,[0,1]],T[:,[1,2]],T[:,[2,0]]]),1); k=np.unique(e[:,0].astype(np.int64)*(1<<32)+e[:,1]); return np.c_[k>>32,k&0xffffffff].astype(int)
for lev,I in enumerate(its):
    if lev: e=edges(tri(X)); M=X[e[:,0]]+X[e[:,1]]; held=np.concatenate([held,held[e[:,0]]&held[e[:,1]]]); X=np.concatenate([X,M/np.linalg.norm(M,axis=1)[:,None]])
    for i in range(I):
        if i in (I//3,2*I//3,I-3) and i<I-1:   # drop free points that crowd a neighbor
            e=edges(tri(X)); l=R*np.linalg.norm(X[e[:,0]]-X[e[:,1]],axis=1); k=l<.78*size(X[e[:,0]])*2**(len(its)-1-lev); e=e[k]
            drop=np.where(held[e[:,1]],e[:,0],e[:,1]); drop=drop[~held[drop]]; keep=np.ones(len(X),bool); keep[drop]=False; X=X[keep]; held=held[keep]
        T=tri(X); a,b,c=X[T[:,0]],X[T[:,1]],X[T[:,2]]; ar=.5*np.linalg.norm(np.cross(b-a,c-a),axis=1); Y=np.zeros_like(X); W=np.zeros(len(X))
        for j in range(3):
            v=X[T[:,j]]; o=X[T[:,(j+1)%3]]+X[T[:,(j+2)%3]]; cen=(22*v+7*o)/36  # the cell's share of the triangle
            cen=cen/np.linalg.norm(cen,axis=1)[:,None]; w=ar*size(cen)**-4.
            for d in range(3): Y[:,d]+=np.bincount(T[:,j],w*cen[:,d],len(X))
            W+=np.bincount(T[:,j],w,len(X))
        Y/=W[:,None]; X=X+np.where(held,0,1.6)[:,None]*(Y-X); X/=np.linalg.norm(X,axis=1)[:,None]
    print('level',lev,'points',len(X),f'{time.time()-t0:.0f}s',flush=True)
T=tri(X); e=edges(T); L=np.linalg.norm(X[e[:,0]]-X[e[:,1]],axis=1)*R; deg=np.bincount(e.ravel(),minlength=len(X)); r=R*np.arccos(np.clip(X@sd,-1,1))
print('sides',{int(k):int((deg==k).sum()) for k in np.unique(deg)}); near=r<350; print('not six within 350 km',int((deg[near]!=6).sum()),'of',int(near.sum()))
lo=np.full(len(X),1e9);hi=np.zeros(len(X))
for s in (0,1): np.minimum.at(lo,e[:,s],L);np.maximum.at(hi,e[:,s],L)
q=hi/lo; S=size(X)
print('longest/shortest side-to-side distance: median %.3f, 99%% %.3f, worst %.3f; within 350 km worst %.3f'%(np.median(q),np.percentile(q,99),q.max(),q[near].max()))
print('spacing/wanted: 1%%,50%%,99%% ',np.percentile(lo/S,[.1,1,50]),np.percentile(hi/S,[50,99,99.9])); print('smallest spacing km',lo.min(),'where',r[lo.argmin()],'; within 350 km',np.percentile(lo[near],[0,1,50]))
# the step: 0.4 of the spacing over the signal, here 360 m/s everywhere
print('step at 0.4, global rule %.2f s; median of fine zone %.2f s'%(400*lo.min()/360,400*np.median(lo[near])/360))
np.savez(out,X=X,deg=deg)

b=[0,350,500,800,1300,2000,4000,8000,20100]
for a0,a1 in zip(b,b[1:]):
    k=(r>=a0)&(r<a1); print(f'{a0}-{a1} km: {k.sum()} cells, {(deg[k]!=6).sum()} not six-sided, spacing smallest {lo[k].min():.2f} median {np.median(lo[k]):.1f}')
