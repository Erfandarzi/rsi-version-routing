"""Study 9. 216 short searches on three further tasks, with 1 to 8 different versions each: routing against one winner."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from data import *; from policies import *
D, N, inf, meta = [], [], [], []
for s in short_searches():
    X, _ = vectors(s["tokens"]); Y = s["Y"]; assert Y.shape[0] == len(X) == 240; r, c = Router(Panel(X[:96], X[96:]), Y[:96]), np.arange(Y.shape[1]); D.append(np.stack([hits(Y[96:], r.winner(c)), hits(Y[96:], r.route(c))])); N.append(len(c)); inf.append(np.isinf(LAMBDAS[r.penalty(c)])); meta.append((s["block"], s["task"], s["solver"]))
D = np.array(D); np.savez_compressed(OUT / "s9.npz", D=D.astype(np.int8), N=N, inf=inf, block=[m[0] for m in meta], task=[m[1] for m in meta], solver=[m[2] for m in meta]); print(len(D), "searches,", np.mean(N).round(2), "different versions on average; one winner and routing:", D.sum((0, 2)).astype(int), "of", D.shape[0] * 144, "| back to one winner in", sum(inf))
