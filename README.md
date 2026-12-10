# Toy surrogate models demo.

The MLP and PMM models demonstrated here are the kind one might use to estimate fitness in evolutionary computation to reduce cycle times. Note this does not demo actual use in EC.

Uses data from [*Surrogate Models for Linear Response (SMLR)*](https://github.com/ascsn/SMLR) for demos:
- `data/beta_decay_data_Ni_80/`: strength files and half-life tables used by SMLR project Beta-decay emulators. Associated SMLR paper for the borrowed data:
  > L. Jin *et al.*, “Surrogate Models for Linear Response,” 2025.

See [SUMMARY.md](SUMMARY.md) for overview and [REPORT.md](REPORT.md) for findings about some limitations of PMMs/MLPs in this context. (Also describes difficulties I encountered in trying to make this work; I leaned hard on advice from Claude.) There are some plots in [results](results) showing predictions and loss curves.

See [LEARNING.md](LEARNING.md) for info on what I think I'd need to study to feel confident using this in an actual project.

## To replicate:

```bash
cd surrogate-toy-trainer
uv sync                          # Python 3.15, PyTorch 2.15.0 [PyTorch], NumPy, matplotlib
uv run python src/report.py      # about 4 minutes, one CPU thread; writes results/
```
