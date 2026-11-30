import numpy as np
from scipy import sparse
from src.manifold.mesh import edge_to_faces
from src.manifold.invariants import compute_invariants
from src.manifold.geometry import oriented_area

def validate(points, faces):
    n=len(points); edges=edge_to_faces(faces)
    if len(set(tuple(sorted(f)) for f in faces)) != len(faces): raise ValueError('Duplicate face')
    if any(min(f)<0 or max(f)>=n or oriented_area(points,f)<=1e-12 for f in faces): raise ValueError('Invalid face')
    inv=compute_invariants(n,faces)
    if inv.nonmanifold_edges or not inv.orientable or inv.connected_components!=1 or inv.boundary_loops!=1 or inv.euler_characteristic!=1: raise ValueError('Expected triangulated disk')
    links=[{} for _ in points]; boundary=set(v for e,o in edges.items() if len(o)==1 for v in e)
    for f in faces:
        for v in f:
            a,b=[x for x in f if x!=v]; links[v].setdefault(a,set()).add(b); links[v].setdefault(b,set()).add(a)
    for v,l in enumerate(links):
        if not l: raise ValueError('Isolated vertex')
        seen=set(); todo=[next(iter(l))]
        while todo:
            a=todo.pop()
            if a not in seen: seen.add(a); todo.extend(l[a]-seen)
        degrees=sorted(map(len,l.values()))
        if len(seen)!=len(l) or degrees!=([1,1]+[2]*(len(l)-2) if v in boundary else [2]*len(l)): raise ValueError('Invalid vertex link')
    return inv

def operators(points, faces):
    # Piecewise linear FEM gradient; two components per triangle.
    rows=[]; cols=[]; vals=[]; areas=[]; mass=np.zeros(len(points))
    for i,f in enumerate(faces):
        p=points[list(f)]; a=oriented_area(points,f); areas.append(a); mass[list(f)]+=a/3
        b=np.linalg.inv(np.column_stack((np.ones(3),p)))[1:,:]
        for k in range(2):
            for j,v in enumerate(f): rows.append(2*i+k); cols.append(v); vals.append(b[k,j])
    G=sparse.csr_matrix((vals,(rows,cols)),shape=(2*len(faces),len(points)))
    return G,np.repeat(areas,2),mass
