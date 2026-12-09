# Toy surrogate.

## 1. Summary

- I rebuilt, in my own code, a small procedure for training a surrogate of a simulator: load simulator runs, split them, scale them, fit a baseline, train two models, and measure them.
- The data are 225 published runs of a nuclear-physics solver, two inputs and one output each [Jin2025, SMLR-code]. It is a stand-in for the real target, an XFdtd antenna-fitness surrogate inside ECLIPSE [Foreback2026], and shares nothing with it but the procedure.
- All models are accurate inside the region they were trained on (0.1 to 3 % error). Outside it they are 2 to 14 % off, and nothing measured inside the region predicts which model or which training run will be good outside.
- I can now carry out this procedure with guidance. I could not yet do it unguided without mistakes; section 5 lists the ones I made.

## 2. Results

Mean relative error of the predicted half-life, in percent. Winning restart of five, chosen by validation loss.

| Model | Trainable numbers | Train | Validation | Test (outside the training region) |
|---|---|---|---|---|
| Quadratic polynomial | 6 | 2.80 | 2.87 | 9.58 |
| MLP, 2 → 32 → 32 → 1, tanh | 1,185 | 0.11 | 0.13 | 10.68 |
| PMM, 5 × 5 | 35 independent (55 stored) | 0.09 | 0.12 | 10.05 |

Every restart (`results/restart_spread.png`):

| Seed | MLP validation | MLP test | MLP test without checkpointing | PMM validation | PMM test |
|---|---|---|---|---|---|
| 0 | 0.15 | 9.04 | 35.40 | 0.21 | 8.74 |
| 1 | 0.16 | 11.25 | 34.15 | 0.14 | 8.68 |
| 2 | 0.20 | 7.40 | 17.78 | 0.20 | 2.60 |
| 3 | 0.12 | 14.26 | 41.87 | 0.57 | 2.40 |
| 4 | 0.13 | 10.68 | 36.68 | 0.12 | 10.05 |

What the numbers support:

1. **Validation error does not predict extrapolation error.** Validation errors are all between 0.1 and 0.6 %; test errors run from 2.4 to 14.3 %. For the PMM, the restart that validation chose (seed 4) is the worst of the five outside the region, and the one with the worst validation error (seed 3) is the best. Ten points are too few to claim a trend, but they are enough to say that choosing by validation did not help here.
2. **Keeping the best validation checkpoint mattered a great deal for the MLP.** Its validation loss stopped improving before step 5,000 of 20,000. At the kept checkpoint its test error is 7 to 14 %; at the final step it is 18 to 42 %. The PMM was still improving at step 20,000 and shows no such effect.
3. **The random start matters as much as the model type.** PMM test error ranges over a factor of four across starts.
4. **A plain polynomial is a serious competitor on this data.** In reference run, on a different random split, a degree-6 polynomial (28 coefficients) reached 0.04 % validation and 0.69 % test error, better than any PMM or MLP restart in either run. I have reproduced only the quadratic; the sweep over degrees is not in my code.
5. **First reported PMM result, 0.83 %, was the best of five restarts** (the others: 2.1, 3.1, 4.2 and 8.9 %). My rebuild is what exposed this. A single winning number hides the spread, so results should be reported per restart.

Comparison with the reference run (different split): quadratic 2.64 / 3.08 / 9.72; MLP 0.10 / 0.12 / 30.31; PMM 0.05 / 0.04 / 0.83. The quadratic agrees closely. The two neural models agree inside the region and differ outside it by the amounts that restarts and splits explain.

## 3. Protocol, as run

```sh
cd /home/kaben/Work/code/kaben/surrogate-toy-mine
uv sync                          # Python 3.15, PyTorch 2.15.0 [PyTorch], NumPy, matplotlib
uv run python src/report.py      # about 4.5 minutes on one CPU thread; writes results/
```

1. **Load.** Read each `half_life_Ni_80_<beta>_<alpha>.txt` in `/home/kaben/Work/code/ascsn/SMLR/beta_decay_data_Ni_80/` [SMLR-code]: 225 runs, inputs alpha in [0, 2] and beta in [0, 1] on a 15 × 15 grid, output a half-life from 0.0131 s to 3.20 s.
2. **Split.** Runs with 0.2 ≤ alpha ≤ 1.8 and 0.1 ≤ beta ≤ 0.9 (121) are shuffled with seed 0; 24 go to validation and 97 to training. The 104 runs outside are the test set, so the test measures extrapolation. The rectangle is the SMLR training region [SMLR-code].
3. **Scale.** Inputs standardized; output log10 then standardized; statistics from the training set only. The inverse maps predictions back to seconds.
4. **Baseline.** Least-squares fit of 1, a, b, a², ab, b² to the scaled training output.
5. **Train.** For each model, 5 restarts (seeds 0 to 4), each 20,000 full-batch Adam steps [Kingma2015] at learning rate 0.01 on mean squared error, float64. Validation loss checked every 100 steps; the parameters at its lowest value are kept; the restart with the lowest validation loss wins. MLP as in the table above. PMM: prediction is the middle eigenvalue of D + a·S₁ + b·S₂, with D diagonal and S₁, S₂ symmetric 5 × 5, all entries drawn uniformly from [−1, 1] [Cook2025, Jin2025].
6. **Measure.** Mean of |predicted − simulated| ÷ simulated, in seconds, on each set, for every restart, at the kept checkpoint and at the final step.
7. **Save.** `results/results.json`, `predictions.png`, `loss_curves.png`, `restart_spread.png`; console output in `results-log.txt`.

Known weaknesses of this protocol as coded: files are read in filesystem order, so the split is reproducible on this machine but not guaranteed elsewhere; `src/pmm.py` on its own uses 5,000 steps, too few (the report script overrides it to 20,000); one split only; trained parameters are not saved to disk; no GPU is used or needed.

## 4. My state of knowledge

Statements about what I did are from the session record. Where I say "understand", it means I explained it back or used it correctly once, not that it is secure.

**Can do now, shown by working code**
- Load and split simulator data; scale with training statistics and invert the scaling.
- Fit and evaluate a least-squares baseline.
- Write a PyTorch training loop with validation checkpointing and restarts, for an MLP and for a model with an eigendecomposition inside.
- Measure error in original units on separate sets.

**Understand after correction**
- Validation versus test set: I had the two swapped on first attempt and right on the second.
- Loss versus reported error: I took them for the same thing at first.
- Why a test set outside the training region answers a different question from one inside.
- Why the output is fitted as a logarithm, and that the base is irrelevant after standardizing.
- What restarts are and why the winner must be chosen on data other than the test set.
- How a PMM turns inputs into a prediction, at the level of one explanation heard at 3 AM.

**Mistakes I made that an unguided run would have shipped**
- Scaling each set with its own statistics.
- An index error that NumPy broadcasting turned into a wrong number instead of a crash (errors of 150 to 780 % instead of 3 %); caught only because the expected answer was known.
- A restart loop that returned the last restart instead of the best; invisible in the output because the last happened to be the best.
- Assertions that demanded another run's numbers to four digits.

**Need to review** (from `LEARNING.md`)
- Least squares and the normal equations: could derive, rusty.
- NumPy broadcasting and boolean indexing: known once, avoided here.
- The spectral theorem for Hermitian and unitary matrices, and the derivative of a simple eigenvalue.
- Adam: I know what it does in outline, not its update rule.

**Not covered at all**
- Polynomial sweep, my own plots, my own written protocol.
- Hyperparameter search, regularization, mini-batches, learning-rate schedules.
- GPU training.
- Noisy or failed simulations; sampling plans for many inputs.
- Using a surrogate inside an evolutionary run: evolution control and false optima [Jin2005]. This is the part closest to my old expertise and I have not yet read it.
- Antenna representation, XFdtd, electromagnetics. I am not a physicist or an engineer.
- The physics of the solver behind this dataset, skipped on purpose.

**Background I bring** (my own statements): lead developer of Avida from about 2000, at Caltech briefly and then Michigan State, with evolutionary-computation knowledge about 20 years out of date; a bachelor's degree in pure mathematics, Reed College, 1999; several years of unguided self-study of AI on a GPU server I built.

## References

- [Cook2025] P. Cook, D. Jammooa, M. Hjorth-Jensen, D. D. Lee, D. Lee. "Parametric matrix models." Nature Communications 16, 5929 (2025). doi:10.1038/s41467-025-61362-4.
- [Foreback2026] M. Foreback et al. "ECLIPSE: An Evolutionary Computation Library for Instrumentation Prototyping in Scientific Engineering." arXiv:2601.05098v3 (2026).
- [Jin2005] Y. Jin. "A comprehensive survey of fitness approximation in evolutionary computation." Soft Computing 9(1), 3-12 (2005). doi:10.1007/s00500-003-0328-5.
- [Jin2025] Jin et al. "Surrogate Models for Linear Response." arXiv:2510.13989v1 [physics.comp-ph] (2025). Overview page: https://smlr.ascsn.net.
- [Kingma2015] D. P. Kingma, J. Ba. "Adam: A Method for Stochastic Optimization." ICLR 2015. arXiv:1412.6980.
- [PyTorch] A. Paszke et al. "PyTorch: An Imperative Style, High-Performance Deep Learning Library." NeurIPS 2019. Version used: 2.15.0.
- [Rolla2024] J. Rolla, B. Reynolds, D. Wells, J. Weiler, A. Connolly, R. Debolt. "Design of Antennas from Primitive Shapes Using Genetic Algorithms." Report, 2024-05-15.
- [SMLR-code] Code and data for [Jin2025], https://github.com/ascsn/SMLR, commit `6c1c259bff` (no licence file). Dataset: its folder `beta_decay_data_Ni_80/`.
