# Toy surrogate: one-page summary

Kaben Nanlohy, 2026-12-09. Detail, protocol, citations: `REPORT.md`.

**What I did.** Over about 15 hours, using Claude as a tutor and to help me debug, I rebuilt a surrogate-training procedure: load 225 published simulator runs (2 inputs, 1 output) [Jin2025, SMLR-code], split, scale, fit a baseline, train two models, measure. The test set lies outside the region the models trained on. I did this with guidance (pseudocode for the models; three bugs found in review), not yet unguided.

**Result** (error of the predicted output; `results/results.json`):

| Model | Inside training region | Outside it | Outside, range over 5 random starts |
|---|---|---|---|
| Quadratic polynomial | 2.9 % | 9.6 % | same every time |
| Neural network (MLP) | 0.13 % | 10.7 % | 7 to 14 % |
| Parametric matrix model (PMM) [Cook2025] | 0.12 % | 10.1 % | 2.4 to 10.1 % |

**What it shows.**
1. Accuracy inside the training region does not predict accuracy outside it: the PMM start that looked best inside was the worst outside.
2. A surrogate in an evolutionary run is asked mostly about designs outside its training data, so the real simulator must stay in the loop [Jin2005].
3. Simple baselines compete: in Claude's reference run a degree-6 polynomial gave 0.7 % outside, better than any restart of either model.
4. Report every random start. The first PMM figure, 0.83 %, was the best of five; my rebuild exposed that.

**What it does not show.** Anything about antennas. Two smooth inputs on a full grid is the easiest case; an antenna design has many more inputs. No dataset size, run time or accuracy for an XFdtd surrogate follows. No GPU was needed.

**Learn next, in order.**
1. Surrogates inside evolutionary algorithms: evolution control, false optima [Jin2005].
2. How ECLIPSE represents an antenna; what XFdtd returns [Foreback2026, Rolla2024].
3. Model tuning: hyperparameter search, regularization, mini-batches.
4. Review: least squares, NumPy broadcasting, the spectral theorem, Adam.

**Background.** Lead developer of Avida for several years from about 2000 (evolutionary computation, about 20 years out of date). BA in pure mathematics, Reed College, 1999. Not a physicist or engineer. Years of self-study of AI on a GPU server I built.

**Open questions for the team.** Do past ECLIPSE runs keep designs and gain patterns? How long does one XFdtd run take? Should the surrogate predict fitness or the gain pattern? Who owns the surrogate work?

References: [Cook2025] Cook et al., Nature Communications 16, 5929 (2025), doi:10.1038/s41467-025-61362-4. [Foreback2026] Foreback et al., arXiv:2601.05098v3. [Jin2005] Y. Jin, Soft Computing 9(1), 3-12 (2005), doi:10.1007/s00500-003-0328-5. [Jin2025] Jin et al., arXiv:2510.13989v1. [Rolla2024] Rolla et al., "Design of Antennas from Primitive Shapes Using Genetic Algorithms", 2024-05-15. [SMLR-code] https://github.com/ascsn/SMLR, commit `6c1c259bff`.
