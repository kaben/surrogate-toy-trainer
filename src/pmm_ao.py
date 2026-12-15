"""
Affine observable PMM (AO-PMM): a parametric matrix model with primary AND
secondary matrices, following Cook et al. 2025 [Cook2025], Methods S2 and S5.

    P. Cook, D. Jammooa, M. Hjorth-Jensen, D. D. Lee, D. Lee,
    "Parametric matrix models", Nat. Commun. 16, 5929 (2025),
    doi:10.1038/s41467-025-61362-4  (arXiv:2401.11694v6).

Notation (kept as in the paper)
-------------------------------
c_l           input features, l = 1..p                      (here p = 2: alpha, beta)
M({c_l})      the primary matrix, affine in the inputs:
                  M = M_0 + sum_l c_l M_l                   (Eq. S3)
              M_0..M_p are p+1 independent trainable Hermitian n x n matrices.
v^(i)         the i-th eigenvector of M, i = 1..r_bar, taking the r_bar
              eigenvectors whose eigenvalues have the LARGEST MAGNITUDE.
              With several primary matrices the paper writes v_j^(i):
              subscript j = which primary matrix P_j, superscript (i) = which
              eigenvector of it ("v_k^(i) is the i-th eigenvector for primary
              matrix H_k", text under Eq. S13).
Delta_kij     secondary matrices: trainable Hermitian n x n, one per output k
              and per eigenvector pair (i, j), with Delta_kij = Delta_kji.
g_k           trainable bias for output k.

Output (Eq. S10):

    z_k = g_k + sum_{i,j=1}^{r_bar} |v^(i)† Delta_kij v^(j)|^2  -  1/2 ||Delta_kij||_2^2

  * i == j : |expectation value of Delta in state v^(i)|^2
    i != j : |transition amplitude between v^(i) and v^(j)|^2 ("transition probability")
  * The |.|^2 kills the arbitrary phase (sign, for real matrices) that eigh
    puts on each eigenvector, so the output is a smooth function of M.
  * ||.||_2 is the spectral norm (largest singular value). The paper calls the
    -1/2 ||Delta||^2 term a fixed bias that makes z unbounded below as well as
    above. Its subscripts kij only make sense inside the sum, so I subtract it
    once per (i, j) term.
  * "Equivalently, the sum may be restricted to i <= j" (paper), which is what
    this code does: one Delta per unordered pair.

The existing toy (an affine eigenvalue PMM, AE-PMM) is the special case with
no secondary matrices: output = the middle eigenvalue of M. It is included
below for comparison.

This file was written from the paper's equations, not copied from the Code
Ocean capsule (GPL v3), which this session could not read.
"""

from __future__ import annotations

import argparse
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

torch.set_default_dtype(torch.float64)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def hermitian(a: torch.Tensor) -> torch.Tensor:
    """Turn any square (batch of) matrix into a Hermitian one: (A + A†) / 2.

    For a real tensor this is just symmetrization, (A + A^T) / 2."""
    return 0.5 * (a + a.transpose(-1, -2).conj())


def random_square(*shape: int, n: int, complex_: bool, scale: float) -> torch.Tensor:
    """Random n x n matrices (real or complex) with entries of size ~scale."""
    if complex_:
        re = torch.randn(*shape, n, n)
        im = torch.randn(*shape, n, n)
        return scale * torch.complex(re, im) / math.sqrt(2.0)
    return scale * torch.randn(*shape, n, n)


# ---------------------------------------------------------------------------
# The model with primary + secondary matrices
# ---------------------------------------------------------------------------

class AffineObservablePMM(nn.Module):
    """AO-PMM, Eq. S10 of Cook et al. 2025.

    Args:
        p:        number of input features c_l.
        q:        number of outputs z_k.
        n:        size of the primary and secondary matrices (paper: n_bar).
        r:        number of eigenvectors used (paper: r_bar; 3 in their regressions).
        complex_: Hermitian (True, as in the paper) or real symmetric (False,
                  as in the existing toy) matrices.
    """

    def __init__(self, p: int, q: int = 1, n: int = 5, r: int = 3,
                 complex_: bool = True, init_scale: float | None = None):
        super().__init__()
        assert 1 <= r <= n
        self.p, self.q, self.n, self.r = p, q, n, r
        s = init_scale if init_scale is not None else 1.0 / math.sqrt(n)

        # Primary matrix pieces M_0 and M_1..M_p, stored unconstrained and
        # made Hermitian in forward(). Shape (p+1, n, n).
        self.M_raw = nn.Parameter(random_square(p + 1, n=n, complex_=complex_, scale=s))

        # Secondary matrices Delta_kij for i <= j only. Shape (q, n_pairs, n, n).
        iu = torch.triu_indices(r, r)            # all (i, j) with i <= j
        self.register_buffer("pair_i", iu[0])
        self.register_buffer("pair_j", iu[1])
        n_pairs = iu.shape[1]                    # r (r + 1) / 2
        self.Delta_raw = nn.Parameter(random_square(q, n_pairs, n=n, complex_=complex_, scale=s))

        # Trainable bias g_k.
        self.g = nn.Parameter(torch.zeros(q))

    # -- the pieces, so each step of Eq. S10 can be inspected on its own --------

    def primary(self, c: torch.Tensor) -> torch.Tensor:
        """M({c_l}) = M_0 + sum_l c_l M_l  (Eq. S3).  c: (batch, p) -> (batch, n, n)."""
        M = hermitian(self.M_raw)                          # (p+1, n, n)
        c = c.to(M.dtype)
        return M[0] + torch.einsum("bl,lmn->bmn", c, M[1:])

    def eigvecs(self, c: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Eigenvalues and the r eigenvectors v^(1..r) with largest |eigenvalue|.

        Returns (lam, V): lam (batch, n) ascending, V (batch, n, r) with the
        eigenvectors as columns, ordered by decreasing |eigenvalue|."""
        lam, U = torch.linalg.eigh(self.primary(c))        # ascending eigenvalues
        idx = torch.argsort(lam.abs(), dim=-1, descending=True)[:, : self.r]
        V = torch.gather(U, 2, idx.unsqueeze(1).expand(-1, self.n, -1))
        return lam, V

    def secondary(self) -> torch.Tensor:
        """Hermitian Delta_kij for i <= j: (q, n_pairs, n, n)."""
        return hermitian(self.Delta_raw)

    def forward(self, c: torch.Tensor) -> torch.Tensor:
        """z_k for every sample: c (batch, p) -> z (batch, q)."""
        _, V = self.eigvecs(c)                             # (batch, n, r)
        Delta = self.secondary()                           # (q, P, n, n)
        vi = V[:, :, self.pair_i]                          # v^(i) for each pair, (batch, n, P)
        vj = V[:, :, self.pair_j]                          # v^(j) for each pair, (batch, n, P)

        # Bilinears  v^(i)† Delta_kij v^(j)  ->  (batch, q, P)
        bil = torch.einsum("bmp,kpmn,bnp->bkp", vi.conj(), Delta, vj)

        # Fixed bias: -1/2 * spectral norm squared, one per (k, i, j) -> (q, P)
        fixed = -0.5 * torch.linalg.matrix_norm(Delta, ord=2) ** 2

        z = self.g + (bil.abs() ** 2 + fixed).sum(-1)      # (batch, q)
        return z


# ---------------------------------------------------------------------------
# The existing toy, for comparison: primary matrix only (AE-PMM)
# ---------------------------------------------------------------------------

class AffineEigenvaluePMM(nn.Module):
    """M(a, b) = D + a S1 + b S2, real symmetric; output = middle eigenvalue.

    Same model as the earlier toy (D diagonal, 35 numbers for n = 5)."""

    def __init__(self, p: int = 2, n: int = 5, level: int | None = None):
        super().__init__()
        self.level = n // 2 if level is None else level
        self.D = nn.Parameter(torch.randn(n))
        self.S = nn.Parameter(torch.randn(p, n, n) / math.sqrt(n))
        # only the upper triangle of each S is free; hermitian() below symmetrizes
        self.register_buffer("triu", torch.triu(torch.ones(n, n)))

    def forward(self, c: torch.Tensor) -> torch.Tensor:
        S = hermitian(self.S * self.triu)
        M = torch.diag(self.D) + torch.einsum("bl,lmn->bmn", c, S)
        return torch.linalg.eigvalsh(M)[:, self.level : self.level + 1]


def n_params(model: nn.Module) -> int:
    """Count real numbers that are actually free (complex = 2, Hermitian symmetry respected)."""
    if isinstance(model, AffineObservablePMM):
        n, cplx = model.n, model.M_raw.is_complex()
        per_matrix = n * n if cplx else n * (n + 1) // 2   # free reals in one Hermitian/symmetric matrix
        n_mats = (model.p + 1) + model.q * model.pair_i.numel()
        return n_mats * per_matrix + model.q
    if isinstance(model, AffineEigenvaluePMM):
        n = model.D.numel()
        return n + model.S.shape[0] * n * (n + 1) // 2
    return sum(p.numel() * (2 if p.is_complex() else 1) for p in model.parameters())


# ---------------------------------------------------------------------------
# Toy data: Ni-80 half-lives from the SMLR repository [Jin2025, SMLR-code]
# ---------------------------------------------------------------------------

def load_toy(data_dir: Path, split_seed: int = 0, n_val: int = 24):
    """Same protocol as the earlier toy: inside the SMLR training rectangle
    (0.2 <= alpha <= 1.8, 0.1 <= beta <= 0.9) -> shuffled into train / val;
    everything outside -> test (extrapolation). Target = log10 half-life."""
    rows = []
    for f in sorted(data_dir.glob("half_life_Ni_80_*.txt")):   # sorted: reproducible order
        beta, alpha = (float(x) for x in f.stem.split("_")[-2:])
        rows.append((alpha, beta, float(np.loadtxt(f))))
    a = np.array(rows)
    X, y = a[:, :2], np.log10(a[:, 2:3])
    inside = (X[:, 0] >= 0.2 - 1e-9) & (X[:, 0] <= 1.8 + 1e-9) & (X[:, 1] >= 0.1 - 1e-9) & (X[:, 1] <= 0.9 + 1e-9)
    idx_in = np.flatnonzero(inside)
    np.random.default_rng(split_seed).shuffle(idx_in)
    val, train, test = idx_in[:n_val], idx_in[n_val:], np.flatnonzero(~inside)
    # scaling statistics from the TRAINING set only
    xm, xs, ym, ys = X[train].mean(0), X[train].std(0), y[train].mean(0), y[train].std(0)
    t = lambda A: torch.tensor(A)
    sets = {name: (t((X[i] - xm) / xs), t((y[i] - ym) / ys), y[i])
            for name, i in (("train", train), ("val", val), ("test", test))}
    return sets, (ym, ys)


def train(model: nn.Module, sets, steps: int, lr: float, log_every: int = 0):
    """Full-batch Adam on MSE; keep the parameters with the best validation loss."""
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    Xtr, ytr, _ = sets["train"]
    Xva, yva, _ = sets["val"]
    best, best_state = float("inf"), None
    for step in range(steps):
        opt.zero_grad()
        loss = torch.mean((model(Xtr) - ytr) ** 2)
        loss.backward()
        opt.step()
        sched.step()
        if step % 50 == 0 or step == steps - 1:
            with torch.no_grad():
                v = torch.mean((model(Xva) - yva) ** 2).item()
            if v < best:
                best, best_state = v, {k: x.detach().clone() for k, x in model.state_dict().items()}
            if log_every and step % log_every == 0:
                print(f"  step {step:6d}  train {loss.item():.3e}  val {v:.3e}")
    model.load_state_dict(best_state)
    return best


def rel_err(model, sets, yscale):
    """Mean |pred - true| / true for the half-life in seconds, per set (in %)."""
    ym, ys = yscale
    out = {}
    with torch.no_grad():
        for name, (X, _, ylog) in sets.items():
            pred = 10 ** (model(X).numpy() * ys + ym)
            true = 10 ** ylog
            out[name] = 100 * float(np.mean(np.abs(pred - true) / true))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("data_dir", type=Path, help="SMLR beta_decay_data_Ni_80 folder")
    ap.add_argument("--steps", type=int, default=5000)
    ap.add_argument("--restarts", type=int, default=3)
    ap.add_argument("--lr", type=float, default=1e-2)
    ap.add_argument("--n", type=int, default=5)
    ap.add_argument("--r", type=int, default=3)
    ap.add_argument("--real", action="store_true", help="real symmetric instead of Hermitian")
    ap.add_argument("--models", default="ae,ao")
    args = ap.parse_args()
    torch.set_num_threads(1)

    sets, yscale = load_toy(args.data_dir)
    print({k: len(v[0]) for k, v in sets.items()})
    makers = {
        "ae": lambda: AffineEigenvaluePMM(p=2, n=args.n),
        "ao": lambda: AffineObservablePMM(p=2, q=1, n=args.n, r=args.r, complex_=not args.real),
    }
    for name in args.models.split(","):
        best = None
        for seed in range(args.restarts):
            torch.manual_seed(seed)
            m = makers[name]()
            t0 = time.time()
            v = train(m, sets, args.steps, args.lr)
            e = rel_err(m, sets, yscale)
            print(f"{name} seed {seed}: params {n_params(m)}, val MSE {v:.2e}, "
                  f"err % train {e['train']:.2f} val {e['val']:.2f} test {e['test']:.2f}  ({time.time() - t0:.0f} s)")
            if best is None or v < best[0]:
                best = (v, seed, e)
        v, seed, e = best
        print(f"==> {name} best seed {seed}: train {e['train']:.2f} %  val {e['val']:.2f} %  test {e['test']:.2f} %\n")


if __name__ == "__main__":
    main()
