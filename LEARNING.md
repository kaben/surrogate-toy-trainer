# Things I need to study:

One entry per topic: short description, status (open, enough for now, review, skipped). Open, review and skipped entries are the gap list.

## 1. Primary matrices in parametric matrix models (PMMs)

Status: enough for now (2026-12-08)

- **Primary matrix**: the matrix a PMM diagonalizes; entries depend on the inputs, eigenvalues and eigenvectors carry the outputs [Cook et al. 2025, pp. 1-2, 6].
- **Square**: only square matrices have eigenvalues.
- **Hermitian** (equals its conjugate transpose; real symmetric in the real case): real eigenvalues and an orthonormal eigenbasis, so "k-th eigenvalue" is a sortable real number. Eigenvalues are continuous in the entries, differentiable where simple.
- **Unitary** (conjugate transpose is the inverse): also an orthonormal eigenbasis; eigenvalues on the unit circle. Equals e^{iH} for Hermitian H; suits time evolution or phase.
- **In the toy**: one real symmetric 5 × 5 matrix, M(a, b) = D + a·S1 + b·S2; output is its middle eigenvalue (an "affine eigenvalue PMM" [Cook et al. 2025, p. 8]). No unitary or secondary matrices.
- **Secondary matrices** (not in the toy): further learned matrices S giving outputs v†Sv' for eigenvectors v, v' of the primary matrix [Cook et al. 2025, p. 2].
- **Simple eigenvalue**: multiplicity one. It is smooth in θ, with dλ/dθ = v†(∂M/∂θ)v for unit eigenvector v. Where eigenvalues coincide, sorted eigenvalues stay continuous but can kink: diag(t, −t) has largest eigenvalue |t|.
- Open: gradient behaviour at eigenvalue crossings.
- **Reading**: spectral theorem and self-adjoint, normal and unitary operators: Axler, *Linear Algebra Done Right*, ch. 7; Strang, *Introduction to Linear Algebra*, symmetric matrices section; Horn and Johnson, *Matrix Analysis*, ch. 4. Eigenvalue derivative: Hellmann-Feynman theorem. Chapter numbers from memory. The theorem's statement and the derivative formula suffice for now.

## 2. Why fit log10 of the output

Status: enough for now (2026-12-08)

- Output spans a factor of 244. Squared error on raw values favours long half-lives; on logs a fixed error is a fixed ratio (0.01 in log10 is 2.3 %), matching the reported relative error.
- Undoing the log gives a positive number, so predictions cannot be negative.
- Base is irrelevant: standardizing removes the constant factor. Base 10 follows the SMLR half-life script [SMLR-code, `Beta_decay/helper.py` L713].
- To do: histogram of half-lives against their log10.

## 3. Must the baseline be quadratic?

Status: enough for now (2026-12-08); reproduce the table

- No. Polynomial degrees 1 to 7, same split, test error: 88.9 %, 9.72 %, 4.32 %, 2.24 %, 1.45 %, 0.69 %, 0.72 %. Degree 6 (28 coefficients): 0.04 % validation.
- Degree 6 beats the PMM's typical test error (2 to 10 %) and its best (0.83 %, one of five restarts). The toy does not show the PMM is special: the function is smooth and the untuned MLP extrapolates badly.
- A baseline is a family to sweep. Polynomials can swing outside the data and are impractical with many inputs (degree 6 in 70 inputs: about 2·10⁸ coefficients). Jin recommends polynomials as the first model [Jin 2005, doi:10.1007/s00500-003-0328-5].
- Open: why do polynomials extrapolate so well here? Smoothness, and a test region only an eighth of the rectangle's width beyond it on each side; check both.

## 4. "5 random starts"

Status: enough for now (2026-12-08)

- One start: random initial values for every trainable number (PMM: D, S1, S2 uniform in [−1, 1]; MLP: all weights and biases), then a full training run. Five starts give five candidates; lowest validation loss wins.
- Needed because gradient descent ends in the valley nearest its start. Reference run: five PMM starts ended a factor of 70 apart in validation loss.
- Like replicate populations from different seeds, but only the best is kept: choose on validation, score on test.

## 5. "20,000 Adam steps"

Status: Adam marked **learn more** (2026-12-08); rest enough for now

- One step: (1) for all 97 training points build M and take the middle eigenvalue; (2) mean squared error; (3) gradient with respect to every trainable entry, by backpropagation; (4) update every entry. Full batch, so no randomness after initialization.
- Adam [Kingma and Ba 2015, arXiv:1412.6980]: per-parameter running averages of the gradient and its square; step = rate × average gradient ÷ root of average square. Each parameter moves about `rate` (0.01) per step whatever its gradient scale.
- The PMM stores 55 numbers (full matrices, symmetrized on use); 35 are independent.
- Gap: mini-batches, needed for large datasets.
- To learn Adam: (a) swap it for plain gradient descent and compare loss curves; (b) write its update from Algorithm 1 and check against `torch.optim.Adam`; (c) read sections 1 to 3. Answer: what bias correction is for, what beta1 and beta2 control, why the step is about the learning rate.

## 6. Loss versus error measure

Status: enough for now (2026-12-08)

- Loss: mean squared error of the scaled log10 output; computed every step on training (optimizer target, so differentiable and well scaled) and every 100 steps on validation (checkpoint and restart choice).
- Error measure: mean relative error in seconds, after undoing scaling and log; computed once per set after training; what a person reads.
- Small log-loss implies small relative error, but they differ, and only the error measure touches the test set.

## 7. Validation versus test set

Status: correct on second attempt (2026-12-08)

- Validation: monitored during training, no gradients, makes the choices (checkpoint, restart); overfitting shows here.
- Test: used once at the end, in no choice; the final exam. First attempt had the two swapped; some older texts swap the names.
- Test equals validation error only if drawn from the same region. Here the test set is outside the rectangle on purpose, so the gap measures extrapolation. Test ÷ validation (reference run): quadratic about 3, PMM about 20, MLP about 250.
- Gradient: vector of partial derivatives. Directional derivative: gradient dotted with a direction.

## 8. Linear response theory (the solver's physics)

Status: skipped on purpose (2026-12-08)

- Not needed: the solver is a black box (two numbers in, one out), and antenna physics differs.
- Keep from the paper [Jin et al. 2025, arXiv:2510.13989v1]: output comes from an eigenproblem; predicting the whole intermediate curve needed about ten times fewer runs (p. 12); models reusing the simulator's structure extrapolate more reliably.
- If asked: "I treated the solver as a black box; the dataset is real simulator output, small and public."

## 9. NumPy broadcasting and boolean indexing

Status: skipped for now (2026-12-08): rusty; plain loops used this sprint. Relearn.

- Needed for large datasets and PyTorch code.
- Bug at checkpoint 1.5: indexing a 1-D prediction array with `[1]` gave a scalar that NumPy broadcast against all targets silently (errors of 150 % to 780 % instead of 3 %). Habit: assert equal `.shape` of predictions and targets before computing an error.

## 10. Least squares (polynomial baseline)

Status: **review** (2026-12-08): could derive, rusty

- Model linear in its coefficients c: predictions F c, one row per point, one column per term (1, a, b, a², ab, b²).
- Minimize |F c − y|². Zero gradient gives the normal equations FᵀF c = Fᵀy; F c is the orthogonal projection of y onto F's column space.
- Code: `np.linalg.lstsq(F, y, rcond=None)[0]`, a stable factorization, not FᵀF.
- Review: derive the normal equations; projection view; why QR or SVD beats FᵀF numerically (Strang, orthogonality chapter).

## 11. How a PMM works

Status: walked through once (2026-12-09, 3 AM); recheck rested

1. A recipe turns the input into a symmetric matrix, e.g. M(x) = D + x·S (2 × 2); entries of D and S are the trainable numbers.
2. Its eigenvalues are functions of x; one is the prediction.
3. Without off-diagonal entries eigenvalues are straight lines in x. With them, lines that would cross repel (avoided crossing) into smooth hyperbola-like curves: off-diagonals create curvature.
4. A 5 × 5 matrix has five repelling curves; the middle one can bend several times. With two inputs each eigenvalue is a surface over the (a, b) plane.
5. Training fits that surface to the training points by gradient descent using dλ/dθ = v†(∂M/∂θ)v: the MLP's loop with another function inside.
6. Why: the solver's output is itself an eigenproblem [Jin et al. 2025], and an eigenvalue of an affine matrix grows roughly linearly far from the data where tanh networks flatten [Cook et al. 2025, doi:10.1038/s41467-025-61362-4].

Rebuild result (2026-12-09): PMM test error depends strongly on the start. Five seeds at 20,000 steps: 8.73, 8.72, 2.63, 2.34, 10.25 %. Reference run: 8.87, 4.20, 3.09, 2.12, 0.83 %; the reported 0.83 % was the best of five.

Exercise: work the 2 × 2 case by hand. Eigenvalues of [[d1 + x·s11, x·s12], [x·s12, d2 + x·s22]] from the quadratic formula; plot both against x with s12 = 0 and s12 ≠ 0.
