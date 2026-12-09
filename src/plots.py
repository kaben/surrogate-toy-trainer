#!/usr/bin/env python3
"""
Plots for the surrogate toy.  Written by Claude at Kaben's request (2026-12-09);
everything else in src/ except report.py is Kaben's code.

Data shapes are the ones loader.py uses:
  splits[name] = (X, y)   for name in "train", "validate", "test"
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


SPLIT_NAMES = ("train", "validate", "test")


def plot_predictions(splits, predictions, path):
  """
  One panel per model: surrogate half-life against simulator half-life.

  predictions[model_name][split_name] = array of predicted half-lives (s)
  """
  fig, axes = plt.subplots(1, len(predictions), figsize=(5*len(predictions), 4.5), squeeze=False)
  _, test_y = splits["test"]
  lims = [test_y.min()/2, test_y.max()*2]
  for ax, (model_name, by_split) in zip(axes[0], predictions.items()):
    for split_name in SPLIT_NAMES:
      _, actual_y = splits[split_name]
      ax.loglog(actual_y, by_split[split_name], ".", label=split_name)
    ax.plot(lims, lims, "k-", linewidth=0.5)
    ax.set(title=model_name, xlabel="simulator half-life (s)", ylabel="surrogate half-life (s)")
    ax.legend()
  fig.tight_layout()
  fig.savefig(path, dpi=130)
  plt.close(fig)


def plot_loss_curves(histories, path):
  """
  One panel per model: training and validation loss of the winning restart.

  histories[model_name] = list of (step, train_loss, validate_loss)
  """
  fig, axes = plt.subplots(1, len(histories), figsize=(6*len(histories), 4), squeeze=False)
  for ax, (model_name, history) in zip(axes[0], histories.items()):
    steps, train_loss, validate_loss = zip(*history)
    ax.semilogy(steps, train_loss, label="training")
    ax.semilogy(steps, validate_loss, label="validation")
    ax.set(title=f"{model_name}: winning restart", xlabel="Adam step",
           ylabel="mean squared error (scaled log10 half-life)")
    ax.legend()
  fig.tight_layout()
  fig.savefig(path, dpi=130)
  plt.close(fig)


def plot_restart_spread(per_restart, path):
  """
  Test error against validation error, one dot per restart, one colour per model.

  per_restart[model_name] = list of dicts with "validate" and "test" errors (fractions)
  """
  fig, ax = plt.subplots(figsize=(5.5, 4.5))
  for model_name, restarts in per_restart.items():
    ax.loglog([100*r["validate"] for r in restarts], [100*r["test"] for r in restarts],
              "o", label=model_name)
  ax.set(xlabel="validation error (%), inside the training region",
         ylabel="test error (%), outside it", title="Every restart")
  ax.legend()
  fig.tight_layout()
  fig.savefig(path, dpi=130)
  plt.close(fig)
