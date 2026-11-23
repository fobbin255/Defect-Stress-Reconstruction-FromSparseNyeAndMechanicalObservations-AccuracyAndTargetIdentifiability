from functools import lru_cache
from math import comb
import numpy as np
from numpy.polynomial import Legendre, Polynomial

def material_matrices(nu):
    compliance = (1+nu)*np.array([[1-nu, -nu, 0.], [-nu, 1-nu, 0.], [0., 0., 2.]])
    return compliance, np.linalg.inv(compliance)

@lru_cache(maxsize=128)
def _legendre(order, derivative):
    return Legendre.basis(order).deriv(derivative)

def columns(axis, order, derivative=0, *, horizontal=True):
    z = 2*axis-1 if horizontal else 2*axis
    return np.column_stack([2**derivative*_legendre(i, derivative)(z) for i in range(order+1)])

def airy_axes(points, order, dx=0, dy=0):
    x, y = points[:, 0], points[:, 1]
    indices = [i for i in range(order+1) if i != 1]  # exact duplicate of i=0 after lift
    correction = np.array([(-1)**i*(2+i*(i+1)) for i in range(order+1)])
    factor = ((1-x)**2, -2*(1-x), np.full_like(x, 2.))
    X = np.zeros((len(points), order+1))
    for k in range(min(dx, 2)+1):
        derivative = dx-k
        value = columns(x, order, derivative)
        if derivative == 0:
            value += x[:, None]*correction
        elif derivative == 1:
            value += correction
        X += comb(dx, k)*factor[k][:, None]*value
    bubble = Polynomial([.0625, 0., -.5, 0., 1.])
    Y = sum(comb(dy, k)*bubble.deriv(k)(y)[:, None]*columns(y, order, dy-k, horizontal=False)
            for k in range(min(dy, 4)+1))
    return X[:, indices], Y

def strain_design(points, order):
    x, y = points[:, 0], points[:, 1]
    p, px = columns(x, order), columns(x, order, 1)
    q, qy = columns(y, order, horizontal=False), columns(y, order, 1, horizontal=False)
    product = lambda a, b: np.einsum("ni,nj->nij", a, b).reshape(len(points), -1)
    size = (order+1)**2
    result = np.zeros((len(points), 3, 2*size-1))
    result[:, 0, :size] = product(p+x[:, None]*px, q)
    result[:, 1, size:] = product(p, qy)[:, 1:]
    result[:, 2, :size] = product(x[:, None]*p, qy)
    result[:, 2, size:] = product(px, q)[:, 1:]
    return result

def stress_design(points, order):
    result = []
    for dx, dy, sign in ((0, 2, 1), (2, 0, 1), (1, 1, -1)):
        X, Y = airy_axes(points, order, dx, dy)
        result.append(sign*np.einsum("ni,nj->nij", X, Y).reshape(len(points), -1))
    return np.stack(result, axis=1)