# Things to learn

One entry per topic: the question, a short answer once we have one, and a status (open, enough for now, skipped). Skipped and open entries are the gap list for the presentation.

## 1. Square, Hermitian and unitary primary matrices in parametric matrix models

Status: enough for now (2026-12-08)

- **Primary matrix**: the matrix a PMM diagonalizes. Its entries are functions of the inputs; its eigenvalues and eigenvectors carry the outputs [Cook et al. 2025, pp. 1-2, 6].
- **Square**: only square matrices have eigenvalues.
- **Hermitian** (M equals its conjugate transpose; real symmetric is the real case): the spectral theorem gives real eigenvalues and an orthonormal eigenbasis, so "the k-th eigenvalue" is a real number that can be sorted, and eigenvectors can be normalized and compared. Eigenvalues are continuous in the entries, and differentiable wherever they are simple.
- **Unitary** (conjugate transpose times M is the identity): also normal, so also an orthonormal eigenbasis; eigenvalues lie on the unit circle, e^{iθ}. A unitary is e^{iH} for a Hermitian H, so it is the natural choice when the thing being modelled is a time evolution or a phase.
- **In the toy**: one primary matrix, M(a, b) = D + a·S1 + b·S2, real symmetric 5 × 5, affine in the inputs; output is its middle eigenvalue. The paper calls this form an affine eigenvalue PMM [Cook et al. 2025, p. 8]. No unitary matrices and no secondary matrices appear.
- **Secondary matrices** (not in the toy): outputs can also be v†Sv' for eigenvectors v, v' of the primary matrix and another learned matrix S [Cook et al. 2025, p. 2]. The paper's general regression PMM works this way.
- **Simple eigenvalue**: multiplicity one (not repeated). A simple eigenvalue of M(θ) is a smooth function of θ, with dλ/dθ = v†(∂M/∂θ)v for the unit eigenvector v. Where eigenvalues coincide, the sorted eigenvalues stay continuous but can kink: diag(t, −t) has largest eigenvalue |t|.
- Open sub-question: what happens to the gradient where two eigenvalues cross (Pass 3, item 2).
- **Reading pointer** (chapter numbers from memory; check against your edition): the chapter on operators on inner-product spaces, i.e. self-adjoint, normal and unitary operators and the spectral theorem. S. Axler, *Linear Algebra Done Right*, ch. 7. Shorter and matrix-flavoured: G. Strang, *Introduction to Linear Algebra*, the section on symmetric matrices in the eigenvalues chapter (6.4 in the 5th edition). Reference depth: R. Horn and C. Johnson, *Matrix Analysis*, ch. 4 (Hermitian matrices). For the eigenvalue derivative, look up the Hellmann-Feynman theorem. For the sprint, the spectral theorem's statement and the derivative formula are enough; the chapter is for afterwards.

Reference: P. Cook, D. Jammooa, M. Hjorth-Jensen, D. D. Lee, D. Lee. "Parametric matrix models." Nature Communications 16, 5929 (2025). doi:10.1038/s41467-025-61362-4.

## 2. Why the output is fitted as log10

Status: enough for now (2026-12-08)

- The half-life spans a factor of 244. Squared error on raw values would be dominated by the long half-lives; on the log, a fixed error is a fixed ratio (0.01 in log10 is 2.3 %), which matches the reported measure, mean relative error.
- Undoing the log gives a positive number, so predictions cannot go negative.
- The base does not matter: bases differ by a constant factor, which standardization removes. Base 10 follows the SMLR half-life script [SMLR code, https://github.com/ascsn/SMLR, commit 6c1c259bff, `Beta_decay/helper.py` L713] and reads easily.
- To do in Pass 1: histogram of half-lives against histogram of their log10.

## 3. Does the baseline have to be quadratic?

Status: enough for now (2026-12-08); reproduce the table at checkpoint 1.5

- No. Swept degrees 1 to 7 on the same split: test error falls from 88.9 % (degree 1) through 9.72 % (2), 4.32 % (3), 2.24 % (4), 1.45 % (5) to 0.69 % (6) and 0.72 % (7). Validation error at degree 6 is 0.04 %.
- A degree-6 polynomial (28 coefficients) matches the PMM (35 numbers; 0.04 % validation, 0.83 % test). So the toy does not show the PMM is special; it shows the function is smooth and the untuned MLP extrapolates badly.
- A baseline is a family to sweep, not one model to pick.
- In general high-degree polynomials can swing outside the data, and a full polynomial is impractical with many inputs (degree 6 in 70 inputs: about 2·10⁸ coefficients). Jin's survey recommends polynomials as the first model to try [Y. Jin, Soft Computing 9(1), 3-12, 2005, doi:10.1007/s00500-003-0328-5].
- Open: why does the function extrapolate so well with polynomials? (It is smooth, and the test region extends the training rectangle by only an eighth of its width on each side; check both.)

## 4. What "5 random starts" means

Status: enough for now (2026-12-08)

- One start = one full set of random initial values for every trainable number (for the PMM: D, S1 and S2, uniform in [−1, 1]; for the MLP: all weights and biases), then a complete training run. Five starts = five separate trainings, five candidate models.
- The candidate with the lowest validation loss is kept.
- Needed because gradient descent only goes downhill from where it begins and ends in different valleys: the PMM's five starts ended a factor of 70 apart in validation loss.
- Like replicate populations from different seeds, except only the best is kept, so the choice uses validation data and the final score uses test data.

## 5. What "20,000 Adam steps" means for the PMM

Status: Adam marked **learn more** (Kaben, 2026-12-08); the rest enough for now

- One step: (1) forward: for all 97 training points build M = D + a·S1 + b·S2 and take the middle eigenvalue; (2) loss: mean squared error over the 97; (3) gradient of the loss with respect to every trainable entry, by backpropagation through the eigenvalue; (4) update every entry. Full batch: all 97 points every step, so no randomness after initialization.
- Adam [D. P. Kingma, J. Ba, "Adam: A Method for Stochastic Optimization", ICLR 2015, arXiv:1412.6980]: keeps per-parameter running averages of the gradient and of its square, and steps by rate × average gradient ÷ root of average square, so each parameter moves about `rate` (0.01) per step regardless of gradient scale.
- PMM stores 55 numbers (full matrices, symmetrized on use); 35 are independent.
- Gap: mini-batches (random subset per step), needed for large datasets.
- To learn more about Adam: (a) Pass 3 item 5, swap Adam for plain gradient descent in your own loop and compare loss curves; (b) write Adam's update yourself from Algorithm 1 of the paper (two moving averages, bias correction, about 6 lines) and check it against `torch.optim.Adam`; (c) read sections 1 to 3 of the paper. Open questions to answer then: what the bias correction is for, what beta1 and beta2 control, and why the step size is roughly the learning rate.

## 6. Loss (Step 4) versus error measure (Step 5)

Status: enough for now (2026-12-08)

- Loss: mean squared error of the scaled log10 half-life, computed every step on the training set; it is what the optimizer minimizes, so it must be differentiable and well scaled. Also computed on the validation set to choose the checkpoint and the restart.
- Error measure: mean relative error in seconds, computed once after training on each of the three sets; it is what a person reads. Computed after undoing the scaling and the log.
- Related (small log-loss implies small relative error) but not the same number, and only Step 5 touches the test set.

## 7. Validation set versus test set

Status: correct on second attempt (2026-12-08)

- Validation: monitored during training, never used for gradients, makes the choices (checkpoint, restart). Overfitting shows here.
- Test: used once at the end, took part in no choice; the final exam.
- Pass 0 answer had the two swapped. Some older texts do swap the names.
- Test error equals validation error only if both come from the same region. Here the test set is outside the rectangle on purpose, so the gap measures extrapolation, not a training failure. Test ÷ validation: quadratic about 3, PMM about 20, MLP about 250.
- Terminology: gradient = vector of partial derivatives; directional derivative = gradient dotted with a direction.

## 8. Linear response theory (the physics inside the solver)

Status: skipped on purpose (2026-12-08)

- Not needed: the solver is a black box here (two numbers in, one out), and the antenna problem has different physics.
- Worth keeping from the paper [Jin et al., "Surrogate Models for Linear Response", arXiv:2510.13989v1, 2025]: the output comes from an eigenproblem; the emulator that predicts the whole intermediate curve needed about ten times fewer runs (p. 12); models that reuse the simulator's structure extrapolate more reliably.
- If asked: "I treated the solver as a black box; the dataset was chosen because it is real simulator output, small and public."

## 9. NumPy broadcasting and boolean indexing

Status: skipped for now (Kaben, 2026-12-08): known once, rusty; using plain loops in this sprint to keep the load low. Relearn afterwards.

- Needed later because real datasets are too large for Python loops, and PyTorch code is written in the same style.
- Bitten at checkpoint 1.5 (2026-12-08): indexing a 1-D prediction array with `[1]` gave a scalar, which NumPy broadcast against all targets without error (errors of 150 % to 780 % instead of 3 %). Habit: check that predictions and targets have equal `.shape` before computing any error.

## 10. Least-squares fitting (the polynomial baseline)

Status: **review** (Kaben, 2026-12-08: could derive it, but rusty)

- Model linear in its coefficients c: predictions are F c, where F has one row per data point and one column per term (1, a, b, a², ab, b²).
- Minimize |F c − y|². Gradient zero gives the normal equations FᵀF c = Fᵀy; F c is the orthogonal projection of y onto the column space of F.
- In code: `np.linalg.lstsq(F, y, rcond=None)[0]` (solves it by a stable factorization, not by forming FᵀF).
- To review: derive the normal equations; projection view; why QR or SVD is preferred to FᵀF numerically. Any linear algebra text's chapter on orthogonality and least squares (Strang, *Introduction to Linear Algebra*, the orthogonality chapter).

## 11. How a PMM works

Status: walked through once (2026-12-09, 3 AM); recheck when rested

1. A recipe turns the input into a symmetric matrix: M(x) = D + x·S (2 × 2, one input); the entries of D and S are the trainable numbers.
2. The matrix's eigenvalues are functions of x; one of them is the prediction.
3. Without off-diagonal entries the eigenvalues are straight lines in x. With them, lines that would cross bend away from each other (avoided crossing), giving smooth curves like hyperbola branches. Off-diagonals create curvature.
4. A 5 × 5 matrix has five mutually repelling curves; the middle one can bend in several places. With two inputs, M(a, b) = D + a·S1 + b·S2 and each eigenvalue is a surface over the (a, b) plane.
5. Training: fit that surface to the training points by gradient descent, using dλ/dθ = v†(∂M/∂θ)v. Same loop as the MLP.
6. Why: the solver's own output comes from an eigenproblem [Jin et al. 2025, arXiv:2510.13989], and an eigenvalue of an affine matrix grows roughly linearly far from the data instead of going flat [Cook et al. 2025, doi:10.1038/s41467-025-61362-4].

Finding from rebuild (2026-12-09): PMM test error depends strongly on the random start. Five seeds at 20,000 steps: 8.73, 8.72, 2.63, 2.34, 10.25 %. Claude's five: 8.87, 4.20, 3.09, 2.12, 0.83 %; the reported 0.83 % was the best of five.

Exercise for later: work the 2 × 2 case by hand. Eigenvalues of [[d1 + x·s11, x·s12], [x·s12, d2 + x·s22]] from the quadratic formula; plot both against x with s12 = 0 and s12 ≠ 0.
