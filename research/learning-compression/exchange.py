"""Exact insertion and exchange losses for a subset-trained kernel ridge regressor."""
import numpy as np
from scipy.linalg.blas import dger


def dot_rows(A, B):
    return np.einsum("ij,ij->i", A, B)


class _Selection:
    def __init__(self, Y, ridge):
        self.E = np.array(Y, dtype=float, copy=True)
        self.G = np.empty((len(Y), 0))
        self.S = np.empty(0, dtype=int)
        self.mask = np.zeros(len(Y), bool)
        self.ridge = ridge

    def insertions(self):
        """Exact training squared-error reductions from one addition."""
        denom = self.diagonal() + self.ridge
        gain = (2*dot_rows(self.E, self.U) -
                self.d * dot_rows(self.E, self.E)/denom)/denom
        return np.where(self.mask, -np.inf, gain)

    def exchanges(self):
        """Return candidate indices and the [selected, candidate] gain matrix."""
        s = self.S
        j, = np.nonzero(~self.mask)
        h = self.diagonal()
        a = h[s, None] - self.ridge
        b = h[j][None, :] + self.ridge
        x = self.cross(j)
        det = a*b - x*x
        es, ej = self.E[s], self.E[j]
        us, uj = self.U[s], self.U[j]
        # Twice the cross term in the squared-error reduction.
        linear = 2*(b*dot_rows(es, us)[:, None] + a*dot_rows(ej, uj)[None, :]
                    - x*(es@uj.T + us@ej.T))
        # Norm of the rank-two prediction update.
        l, r, m = dot_rows(es, es)[:, None], dot_rows(ej, ej)[None, :], es@ej.T
        sr = b*b*l + x*x*r - 2*b*x*m
        sj = x*x*l + a*a*r - 2*a*x*m
        cross = (a*b + x*x)*m - x*(b*l + a*r)
        quad = self.d[s, None]*sr + self.d[j][None, :]*sj + 2*self.G[j].T*cross
        return j, (linear - quad/det)/det

    def update(self, j, slot=None):
        """Insert j, optionally removing the example in S[slot]."""
        if slot is None:
            I = np.array([j])
            signs = np.array([1.])
            self.S = np.append(self.S, j)
        else:
            old = self.S[slot]
            I = np.array([old, j])
            signs = np.array([-1., 1.])
            self.S[slot] = j
            self.mask[old] = False
        self.mask[j] = True
        D = self.columns(I)
        C = np.linalg.inv(D[I] + self.ridge*np.diag(signs))
        A = D @ C
        W = self.apply(D)
        L = D.T @ D
        J = W - .5*A@L
        # Retain only the new active columns and diagonal of H².
        if slot is None:
            self.G = np.column_stack((self.G, W[:, -1]))
        else:
            self.G[:, slot] = W[:, -1]
        self.G -= J@A[self.S].T + A@J[self.S].T
        self.d -= 2*dot_rows(A, J)
        P = C @ self.E[I]
        self.U -= W @ P + A @ (self.U[I] - L @ P)
        self.E -= D @ P
        self.adjust(I, A, D, slot)

    def grow(self, size):
        while len(self.S) < size:
            self.update(int(self.insertions().argmax()))
        return self.S.copy()

    def improve(self, limit, tolerance=1e-10):
        """Steepest exchange, up to limit accepted moves. Return moves and last gain."""
        for step in range(limit + 1):
            j, gains = self.exchanges()
            slot, k = np.unravel_index(gains.argmax(), gains.shape)
            best = float(gains[slot, k])
            if step == limit or best <= tolerance:
                return step, best
            self.update(j[k], slot)


class Selector(_Selection):
    """Dense positive semidefinite K. Targets Y have shape [n, outputs]."""

    def __init__(self, K, Y, ridge):
        super().__init__(Y, ridge)
        self.H = np.array(K, dtype=float, order="F", copy=True)
        self.U = self.H @ self.E
        self.d = dot_rows(self.H, self.H)

    def columns(self, indices):
        return self.H[:, indices]

    def cross(self, j):
        return self.H[np.ix_(self.S, j)]

    def diagonal(self):
        return self.H.diagonal()

    def apply(self, D):
        return self.H @ D

    def adjust(self, I, A, D, slot):
        for ai, di in zip(A.T, D.T):
            self.H = dger(-1., ai, di, a=self.H, overwrite_a=1)


class FeatureSelector(_Selection):
    """Exact selection for K = X Xᵀ without constructing n-by-n matrices."""

    def __init__(self, X, Y, ridge):
        super().__init__(Y, ridge)
        self.X = np.asarray(X, dtype=float)
        self.Z = self.X.copy()
        self.U = self.apply(self.E)
        self.d = dot_rows(self.X, self.X @ (self.X.T @ self.X))
        self.h = dot_rows(self.X, self.X)
        self.active = np.empty((len(X), 0))

    def columns(self, indices):
        return self.Z @ self.X[indices].T

    def cross(self, j):
        return self.active[j].T

    def diagonal(self):
        return self.h

    def apply(self, D):
        return self.Z @ (self.X.T @ D)

    def adjust(self, I, A, D, slot):
        self.Z -= A @ self.Z[I]
        self.h -= dot_rows(A, D)
        if slot is None:
            self.active = np.column_stack((self.active, D[:, -1]))
        else:
            self.active[:, slot] = D[:, -1]
        self.active -= A @ D[self.S].T
