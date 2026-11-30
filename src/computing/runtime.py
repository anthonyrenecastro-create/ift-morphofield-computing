from dataclasses import dataclass, asdict
import time, random
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve
from src.manifold.mesh import build_rectangular_triangulation
from src.manifold.geometry import triangle_quality
from src.topology.surgery import attempt_state_driven_surgery
from src.core.mesh_field import operators, validate
from src.experiments.io import environment_metadata, config_hash

@dataclass(frozen=True)
class Config:
    n:int=12
    steps:int=150
    gamma:float=.5
    alpha:float=1.
    mu:float=1.
    diffusion:float=.05
    seed:int=11
    mode:str='adaptive'
    surgery_interval:int=25
    attempts:int=8
    tolerance:float=1e-6

def assemble(points, faces, c):
    G,w,m=operators(points,faces); W=sparse.diags(w); D=sparse.diags(m)
    # Energy: .5*d*||G phi+gamma psi||_W^2 + .5*alpha*||phi||_D^2 + .5*mu*||psi||_W^2 - <s,phi>_D
    A=sparse.bmat([[c.diffusion*(G.T@W@G)+c.alpha*D,c.diffusion*c.gamma*G.T@W],[c.diffusion*c.gamma*W@G,(c.mu+c.diffusion*c.gamma**2)*W]],format='csr')
    source=np.cos(np.pi*points[:,0])*np.cos(np.pi*points[:,1]); b=np.r_[m*source,np.zeros(len(w))]
    return G,A,b,m,w

def run(c=Config()):
    if not (3<=c.n<=40 and 1<=c.steps<=5000 and c.mode in ('fixed','adaptive') and c.surgery_interval>0 and 0<=c.attempts<=50 and np.isfinite([c.gamma,c.alpha,c.mu,c.diffusion,c.tolerance]).all() and c.alpha>0 and c.mu>0 and c.diffusion>0 and c.tolerance>0): raise ValueError('Invalid configuration')
    start=time.perf_counter(); rng=random.Random(c.seed)
    p,f=build_rectangular_triangulation(c.n,c.n,jitter=.08/(c.n-1),seed=c.seed); inv=validate(p,f)
    G,A,b,m,w=assemble(p,f,c); x=np.zeros(A.shape[0]); history=[]; logs=[]; accepted=0
    def energy(A,b,x): return float(.5*x@(A@x)-b@x)
    def objective(faces):
        try: validate(p,faces)
        except ValueError: return 1e100
        g,a,bb,mm,ww=assemble(p,faces,c)
        # Compare equilibrated influence at unchanged nodal potential, not stale face indices.
        phi=x[:len(p)]; psi=-c.diffusion*c.gamma/(c.mu+c.diffusion*c.gamma**2)*(g@phi)
        return energy(a,bb,np.r_[phi,psi])+ .001*np.mean([(1-triangle_quality(p,t))**2 for t in faces])
    for k in range(c.steps+1):
        residual=A@x-b; norm=float(np.linalg.norm(residual)); history.append({'step':k,'energy':energy(A,b,x),'residual':norm})
        if k==c.steps or norm<=c.tolerance: break
        # Preconditioned gradient descent with conservative row-sum bound on symmetric scaled Hessian.
        mass=np.r_[m,w]; scale=1/np.sqrt(mass); B=sparse.diags(scale)@A@sparse.diags(scale); bound=float(np.max(np.asarray(abs(B).sum(axis=1)).ravel())); dt=.9/bound
        x=x-dt*residual/mass
        if not np.isfinite(x).all(): raise FloatingPointError('Nonfinite evolution')
        if c.mode=='adaptive' and (k+1)%c.surgery_interval==0:
            new,ok,_,_,records=attempt_state_driven_surgery(p,f,inv,c.attempts,rng,objective)
            for r in records:
                d=r.to_dict(); d['step']=k+1; logs.append(d)
            if ok:
                validate(p,new); phi=x[:len(p)].copy(); f=new; G,A,b,m,w=assemble(p,f,c); x=np.r_[phi,-c.diffusion*c.gamma/(c.mu+c.diffusion*c.gamma**2)*(G@phi)]; accepted+=1
    ref=spsolve(A,b); phi=x[:len(p)]; psi=x[len(p):]; field=(G@phi+c.gamma*psi).reshape(-1,2)
    # Continuum manufactured solution for natural zero-flux boundary, after eliminating psi.
    eff=c.diffusion*c.mu/(c.mu+c.diffusion*c.gamma**2); exact=np.cos(np.pi*p[:,0])*np.cos(np.pi*p[:,1])/(c.alpha+2*np.pi**2*eff)
    return {'config':asdict(c),'config_hash':config_hash(c),'environment':environment_metadata(),'points':p.tolist(),'faces':[list(t) for t in f],'phi':phi.tolist(),'psi':psi.reshape(-1,2).tolist(),'morphofield':field.tolist(),'history':history,'surgery_log':logs,'accepted_flips':accepted,'topology':asdict(validate(p,f)),'relative_discrete_error':float(np.linalg.norm(x-ref)/np.linalg.norm(ref)),'continuum_rmse':float(np.sqrt(np.sum(m*(phi-exact)**2)/sum(m))),'converged':history[-1]['residual']<=c.tolerance,'seconds':time.perf_counter()-start}
