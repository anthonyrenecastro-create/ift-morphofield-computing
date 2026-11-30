import numpy as np

def stability_check(jacobian, threshold=None, mode='discrete', verbose=True):
    a = np.asarray(jacobian)
    if a.ndim != 2 or a.shape[0] != a.shape[1] or not a.size: raise ValueError('Expected square matrix')
    if mode not in ('discrete','continuous'): raise ValueError('Invalid mode')
    if not np.isfinite(a).all(): return float('nan')
    e = np.linalg.eigvals(a)
    metric = float(max(abs(e)) if mode == 'discrete' else max(e.real))
    limit = (1 if mode == 'discrete' else 0) if threshold is None else threshold
    if verbose: print('Strict linear stability' if metric < limit else 'Marginal or outside stability bound')
    return metric
