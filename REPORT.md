# Toy surrogate

## 1. Summary

- I rebuilt a procedure for training a surrogate of a simulator: load runs, split, scale, fit a baseline, train two models, measure.
- Primary struggles: broadcasting rules in PyTorch.
- Data: 225 published runs of a nuclear-physics solver, two inputs and one output each [Jin2025, SMLR-code]. A stand-in for the real target, an XFdtd antenna-fitness surrogate in ECLIPSE [Foreback2026]; they share only the procedure.
- Inside the training region all models are accurate (0.1 to 3 % error). Outside they are 2 to 14 % off, and nothing measured inside predicts which model or start will be good outside.
- I can carry out this procedure with guidance, not yet unguided; section 4 lists my mistakes.

## 2. Results

Mean relative error of the predicted half-life, %. Winner of five restarts, chosen by validation loss.

| Model | Trainable numbers | Train | Validation | Test (outside region) |
|---|---|---|---|---|
| Quadratic polynomial | 6 | 2.80 | 2.87 | 9.58 |
| MLP, 2 → 32 → 32 → 1, tanh | 1,185 | 0.11 | 0.13 | 10.68 |
| PMM, 5 × 5 | 35 independent (55 stored) | 0.09 | 0.12 | 10.05 |

Every restart (`results/restart_spread.png`):

| Seed | MLP validation | MLP test | MLP test at final step | PMM validation | PMM test |
|---|---|---|---|---|---|
| 0 | 0.15 | 9.04 | 35.40 | 0.21 | 8.74 |
| 1 | 0.16 | 11.25 | 34.15 | 0.14 | 8.68 |
| 2 | 0.20 | 7.40 | 17.78 | 0.20 | 2.60 |
| 3 | 0.12 | 14.26 | 41.87 | 0.57 | 2.40 |
| 4 | 0.13 | 10.68 | 36.68 | 0.12 | 10.05 |

What the numbers support:

1. **Validation error does not predict extrapolation error.** Validation 0.1 to 0.6 %; test 2.4 to 14.3 %. The PMM restart validation chose (seed 4) is the worst outside; the worst on validation (seed 3) is the best outside. Ten points are too few for a trend, enough to show validation did not help here.
2. **Best-validation checkpointing mattered for the MLP.** Its validation loss stopped improving before step 5,000 of 20,000: test error 7 to 14 % at the kept checkpoint, 18 to 42 % at the final step. The PMM was still improving at step 20,000.
3. **The random start matters as much as the model:** PMM test error varies fourfold across starts.
4. **A plain polynomial competes.** In Claude's reference run (different split), degree 6 (28 coefficients) gave 0.04 % validation and 0.69 % test, better than any restart of either model in either run. My code reproduces only the quadratic; the degree sweep is not in it.
5. **Claude's first PMM figure, 0.83 %, was the best of five restarts** (others: 2.1, 3.1, 4.2, 8.9 %). My rebuild exposed this: report every restart.

Reference run (Claude's code, different split): quadratic 2.64 / 3.08 / 9.72; MLP 0.10 / 0.12 / 30.31; PMM 0.05 / 0.04 / 0.83. The quadratic agrees closely; the neural models agree inside the region and differ outside by what restarts and splits explain.

## 3. Protocol

```sh
cd /home/kaben/Work/code/kaben/surrogate-toy-mine
uv sync                          # Python 3.15, PyTorch 2.15.0 [PyTorch], NumPy, matplotlib
uv run python src/report.py      # about 4 minutes, one CPU thread; writes results/
```

1. **Load.** Each `half_life_Ni_80_<beta>_<alpha>.txt` in `/home/kaben/Work/code/ascsn/SMLR/beta_decay_data_Ni_80/` [SMLR-code]: 225 runs, alpha in [0, 2] and beta in [0, 1] on a 15 × 15 grid, half-life 0.0131 to 3.20 s.
2. **Split.** Runs with 0.2 ≤ alpha ≤ 1.8 and 0.1 ≤ beta ≤ 0.9 (121; the SMLR training region [SMLR-code]) are shuffled with seed 0: 24 validation, 97 training. The 104 outside are the test set, so the test measures extrapolation.
3. **Scale.** Standardize inputs; log10 then standardize output; statistics from training only; the inverse returns seconds.
4. **Baseline.** Least squares on 1, a, b, a², ab, b².
5. **Train.** Per model, 5 restarts (seeds 0 to 4) of 20,000 full-batch Adam steps [Kingma2015], rate 0.01, mean squared error, float64. Validation checked every 100 steps; lowest-validation parameters kept; the restart with the lowest validation loss wins. PMM: middle eigenvalue of D + a·S₁ + b·S₂, D diagonal, S₁ and S₂ symmetric 5 × 5, entries uniform in [−1, 1] [Cook2025, Jin2025].
6. **Measure.** Mean of |predicted − simulated| ÷ simulated, in seconds, per set and per restart, at the kept checkpoint and the final step.
7. **Save.** `results/` (`results.json`, `predictions.png`, `loss_curves.png`, `restart_spread.png`); console output in `results-log.txt`.

Weaknesses: files are read in filesystem order (split not guaranteed reproducible elsewhere); `src/mlp.py` and `src/pmm.py` alone use 5,000 steps (too few for the PMM; `report.py` uses 20,000); one split; parameters not saved; no GPU used or needed.

## 4. State of knowledge

"Understand" means explained back or used correctly once, not secure.

**Can do, shown by working code** (models written from Claude's pseudocode)
- Load, split and scale simulator data with training statistics; invert the scaling.
- Fit and evaluate a least-squares baseline.
- Write a PyTorch training loop with validation checkpointing and restarts, for an MLP and a model with an eigendecomposition inside.
- Measure error in original units per set.

**Understand after correction**
- Validation versus test set (swapped at first).
- Loss versus reported error (conflated at first).
- Why an outside-region test set asks a different question.
- Why fit a logarithm; the base is irrelevant after standardizing.
- Restarts; why the winner is chosen on non-test data.
- How a PMM turns inputs into a prediction, from one explanation at 3 AM.

**Mistakes an unguided run would have shipped**
- Scaling each set with its own statistics.
- An index error that NumPy broadcasting turned into wrong numbers instead of a crash (150 to 780 % error instead of 3 %); caught only because the expected answer was known.
- A restart loop returning the last restart, not the best; invisible because the last happened to be best.
- Assertions demanding another run's numbers to four digits.

**Review** (`LEARNING.md`)
- Least squares and the normal equations (could derive, rusty).
- NumPy broadcasting and boolean indexing (avoided here).
- Spectral theorem for Hermitian and unitary matrices; derivative of a simple eigenvalue.
- Adam's update rule (outline only).

**Not covered**
- Degree sweep, my own plots, my own written protocol.
- Hyperparameter search, regularization, mini-batches, learning-rate schedules.
- GPU training.
- Noisy or failed simulations; sampling plans for many inputs.
- Surrogates inside evolutionary runs: evolution control, false optima [Jin2005]. Closest to my old expertise; not yet read.
- Antenna representation, XFdtd, electromagnetics; I am not a physicist or engineer.
- The solver's physics (skipped on purpose).

**Background** lead developer of Avida from about 2000, Caltech briefly then Michigan State, evolutionary-computation knowledge about 20 years out of date; BA pure mathematics, Reed College, 1999; years of self-study of AI on a GPU server I built.

## References

- [Cook2025] P. Cook, D. Jammooa, M. Hjorth-Jensen, D. D. Lee, D. Lee. "Parametric matrix models." Nature Communications 16, 5929 (2025). doi:10.1038/s41467-025-61362-4.
- [Foreback2026] M. Foreback et al. "ECLIPSE: An Evolutionary Computation Library for Instrumentation Prototyping in Scientific Engineering." arXiv:2601.05098v3 (2026).
- [Jin2005] Y. Jin. "A comprehensive survey of fitness approximation in evolutionary computation." Soft Computing 9(1), 3-12 (2005). doi:10.1007/s00500-003-0328-5.
- [Jin2025] Jin et al. "Surrogate Models for Linear Response." arXiv:2510.13989v1 [physics.comp-ph] (2025). https://smlr.ascsn.net.
- [Kingma2015] D. P. Kingma, J. Ba. "Adam: A Method for Stochastic Optimization." ICLR 2015. arXiv:1412.6980.
- [PyTorch] A. Paszke et al. "PyTorch: An Imperative Style, High-Performance Deep Learning Library." NeurIPS 2019. Version 2.15.0.
- [Rolla2024] J. Rolla, B. Reynolds, D. Wells, J. Weiler, A. Connolly, R. Debolt. "Design of Antennas from Primitive Shapes Using Genetic Algorithms." Report, 2024-05-15.
- [SMLR-code] Code and data for [Jin2025], https://github.com/ascsn/SMLR, commit `6c1c259bff` (no licence file). Dataset: `beta_decay_data_Ni_80/`.
