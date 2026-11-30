import numpy as np

def compute_morpho_field(phi, psi, gamma, spacing=1.0):
    phi, psi = np.asarray(phi, float), np.asarray(psi, float)
    if phi.ndim == 0 or min(phi.shape) < 2 or not np.isfinite(phi).all() or not np.isfinite(psi).all() or not np.isfinite(gamma):
        raise ValueError('Invalid field or coupling')
    g = np.gradient(phi, spacing)
    g = np.stack([g] if phi.ndim == 1 else g)
    if psi.shape == phi.shape: psi = psi[None, ...]
    elif psi.shape != g.shape: raise ValueError('Invalid influence shape')
    return g + gamma * psi
