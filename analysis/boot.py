"""The bootstrap of the paper for averages over runs and questions."""
import numpy as np

def cluster(D, N, stratum, qset, B=10000, seed=1):
    """Draws of sum(D) / sum(N). D and N are runs x questions: the summed outcome and the number of units behind it.
    Runs are resampled within a stratum and questions within their set, and runs that answer the same questions share the draw."""
    D, stratum, qset, g = np.asarray(D, np.float32), np.asarray(stratum), np.asarray(qset), np.random.default_rng(seed); N = np.broadcast_to(np.asarray(N, np.float32), D.shape); m = D.shape[1]
    W = {s: g.multinomial(m, np.full(m, 1 / m), size=B).astype(np.float32) / m for s in sorted(set(qset))}; num, den = np.zeros(B), np.zeros(B)
    for s in sorted(set(stratum)):
        ii = np.flatnonzero(stratum == s); wr = g.multinomial(len(ii), np.full(len(ii), 1 / len(ii)), size=B).astype(np.float32)
        for p in sorted(set(qset[ii])): c = np.flatnonzero(qset[ii] == p); num += ((W[p] @ D[ii[c]].T) * wr[:, c]).sum(1); den += ((W[p] @ N[ii[c]].T) * wr[:, c]).sum(1)
    return num / den
