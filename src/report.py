#!/usr/bin/env python3
"""
I used Claude Code to write this file. -- Kaben.
...
Runs three models end to end and writes results/ (numbers and plots).

Run from the repository root:   uv run python src/report.py
Takes about 4 minutes.
"""

# pyright: basic

import contextlib
import io
import json
from pathlib import Path
import time

import torch

from loader import load, split, Scaler, prediction_error
import quadratic_fit
import mlp
import pmm
import plots
import torch_trainer


OUT = Path("results")
STEPS = 20000   # for both models; pmm.py's own setting is 5000, which is too few for it
RESTARTS = 5
SPLIT_NAMES = ("train", "validate", "test")


def errors_of(predictions, splits):
  return {name: float(prediction_error(predictions[name], splits[name][1])) for name in SPLIT_NAMES}


def run_restarts(
  module,
  builder,
  tensors,
  splits,
  scaler,
):
  """
  Calls train() once per seed; records every restart, not only the winner.
  """
  restarts = []
  for seed in range(RESTARTS):
    torch.manual_seed(seed)
    model = builder()
    started = time.perf_counter()
    with contextlib.redirect_stdout(io.StringIO()):# train() prints every snapshot
      result = torch_trainer.train(
        model,
        tensors["train"],
        tensors["validate"],
        steps = STEPS,
      )
    seconds = time.perf_counter() - started
    with torch.no_grad():
      final_predictions = {name: scaler.unscale_y(model(tensors[name][0]).squeeze().numpy())
                           for name in SPLIT_NAMES}
    model.load_state_dict(result["best_state"])   # back to the best validation checkpoint
    with torch.no_grad():
      predictions = {name: scaler.unscale_y(model(tensors[name][0]).squeeze().numpy())
                     for name in SPLIT_NAMES}
    restarts.append(dict(
      seed = seed,
      best_step = result["best_step"],
      best_validate_loss = float(result["best_loss"]),
      seconds = round(seconds, 1),
      history = [(s["step"], float(s["train_loss"].detach()), float(s["validate_loss"])) for s in result["snapshots"]],
      predictions = predictions,
      final_step_test = errors_of(final_predictions, splits)["test"],   # without checkpointing
      **errors_of(predictions, splits),
    ))
    r = restarts[-1]
    print(f"  seed {seed}: train {100*r['train']:.2f} %, validate {100*r['validate']:.2f} %, "
          f"test {100*r['test']:.2f} % (at final step {100*r['final_step_test']:.2f} %), "
          f"best step {r['best_step']}, {r['seconds']} s")
  return restarts


def main():
  OUT.mkdir(exist_ok=True)
  X, y = load()
  splits = split(X, y)
  scaler = Scaler(splits["train"])
  scaled = {name: scaler.scale(value) for name, value in splits.items()}
  tensors = {name: (torch.tensor(value[0]), torch.tensor(value[1])) for name, value in scaled.items()}

  results = dict(
    steps = STEPS, restarts = RESTARTS,
    sizes = {name: len(splits[name][1]) for name in SPLIT_NAMES}, models = {})
  predictions, histories, per_restart = {}, {}, {}

  # Quadratic baseline.
  c = quadratic_fit.quadratic_fit(scaled["train"])
  predictions["quadratic"] = {name: quadratic_fit.quadratic_prediction(c, scaled[name], scaler)
                              for name in SPLIT_NAMES}
  results["models"]["quadratic"] = dict(parameters = len(c), winner = errors_of(predictions["quadratic"], splits))
  print("quadratic:", results["models"]["quadratic"]["winner"])

  # MLP and PMM, every restart.
  for name, module, builder in [
    ("mlp", mlp, mlp.build_model),
    ("pmm", pmm, pmm.PMM),
  ]:
    print(name)
    restarts = run_restarts(module, builder, tensors, splits, scaler)
    winner = min(restarts, key = lambda r: r["best_validate_loss"])   # chosen by validation only
    predictions[name] = winner["predictions"]
    histories[name] = winner["history"]
    per_restart[name] = restarts
    results["models"][name] = dict(
      parameters = sum(p.numel() for p in builder().parameters()),
      winning_seed = winner["seed"],
      winner = {k: winner[k] for k in SPLIT_NAMES},
      restarts = [{k: r[k] for k in ("seed", "best_step", "best_validate_loss", "seconds", "final_step_test", *SPLIT_NAMES)}
                  for r in restarts],
    )

  (OUT / "results.json").write_text(json.dumps(results, indent=2))
  plots.plot_predictions(splits, predictions, OUT / "predictions.png")
  plots.plot_loss_curves(histories, OUT / "loss_curves.png")
  plots.plot_restart_spread(per_restart, OUT / "restart_spread.png")

  print(f"\n{'model':<10} {'train':>8} {'validate':>9} {'test':>8}   (winning restart)")
  for name, entry in results["models"].items():
    w = entry["winner"]
    print(f"{name:<10} {100*w['train']:>7.2f}% {100*w['validate']:>8.2f}% {100*w['test']:>7.2f}%")
  print(f"\nwrote {OUT}/results.json, predictions.png, loss_curves.png, restart_spread.png")


if __name__ == "__main__":
  main()
