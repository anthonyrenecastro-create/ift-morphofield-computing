import numpy as np
import pytest
from src.core.morphofield import compute_morpho_field
from src.stability.spectral import stability_check
from src.computing.runtime import Config,run,assemble
from src.manifold.mesh import build_rectangular_triangulation
from src.core.mesh_field import validate
from fastapi.testclient import TestClient
from src.api import app

def test_1d(): np.testing.assert_allclose(compute_morpho_field(np.arange(5),np.ones(5),.5),1.5)
def test_vector(): np.testing.assert_allclose(compute_morpho_field(np.zeros((3,4)),np.ones((2,3,4)),2),2)
def test_invalid():
    with pytest.raises(ValueError): compute_morpho_field(np.zeros((3,4)),np.ones(2),1)
def test_stability(): assert stability_check(np.diag([-.2,-1]),mode='continuous',verbose=False)==-.2
def test_mesh():
    p,f=build_rectangular_triangulation(5,5,jitter=0); assert validate(p,f).euler_characteristic==1
    with pytest.raises(ValueError): validate(p,f+[f[0]])
def test_spd():
    p,f=build_rectangular_triangulation(4,4,jitter=0); _,a,*_=assemble(p,f,Config()); assert np.linalg.eigvalsh(a.toarray()).min()>0
@pytest.mark.parametrize('mode',['fixed','adaptive'])
def test_run(mode):
    r=run(Config(n=5,steps=100,mode=mode,surgery_interval=10)); assert r['history'][-1]['residual']<r['history'][0]['residual']; assert r['topology']['euler_characteristic']==1; assert r['relative_discrete_error']<.2
    if mode=='fixed': assert np.max(np.diff([x['energy'] for x in r['history']]))<1e-10

def test_api():
    c=TestClient(app); assert c.get('/health').status_code==200; assert c.get('/').status_code==200; assert c.post('/api/run',json={'n':4,'steps':5}).status_code==200; assert c.post('/api/run',json={'n':100}).status_code==422
