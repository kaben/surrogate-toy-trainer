#!/usr/bin/env python3

# pyright: basic

from glob import glob
from pathlib import Path
import random
import re

import numpy as np


# Data path is `data/` relative to project root.
DATA_ROOT = Path(__file__) / '..' / '..' / 'data'
DATA_ROOT = DATA_ROOT.resolve()
HALF_LIFE_Ni_80_DIR = DATA_ROOT / "beta_decay_data_Ni_80"
beta_alpha_re = re.compile(r"half_life_Ni_80_(\d*\.\d+)_(\d*\.\d+).txt")
SEED = 0


def load(paths = None):
  """
  Load X, y as (alpha, beta), half-lives.
  """
  paths = paths or HALF_LIFE_Ni_80_DIR.glob("*.txt")
  alphas_betas = []
  half_lives = []
  for path in paths:
    match = beta_alpha_re.prefixmatch(path.name)
    if match:
      beta, alpha = match.group(1, 2)
      alphas_betas.append((float(alpha), float(beta)))
      half_lives.append(float(path.read_text().strip()))
  return np.array(alphas_betas), np.array(half_lives)


def split(X, y, val_frac = None, seed = None):
  """
  Split X, y into training, validation, and test sets.
  """
  val_frac = val_frac or 0.2
  seed = seed or SEED
  in_idx = []
  out_idx = []
  for i, (alpha, beta) in enumerate(X):
    if (0.2 <= alpha <= 1.8) and (0.1 <= beta <= 0.9):
      in_idx.append(i)
    else:
      out_idx.append(i)
  random.Random(seed).shuffle(in_idx)
  val_num = round(val_frac*len(in_idx))
  train_idx = in_idx[val_num:]
  val_idx = in_idx[:val_num]
  test_idx = out_idx
  train_X, train_y = X[train_idx], y[train_idx]
  val_X, val_y = X[val_idx], y[val_idx]
  test_X, test_y = X[test_idx], y[test_idx]
  return {
    "train": (train_X, train_y),
    "validate": (val_X, val_y),
    "test": (test_X, test_y),
  }


class Scaler:
  """
  Scales/unscales adataset using means, std of training dataset.
  """
  def __init__(self, train):
    X, y = train
    alphas, betas = X.T
    self.alpha_mean, self.alpha_std = alphas.mean(), alphas.std()
    self.beta_mean, self.beta_std = betas.mean(), betas.std()
    log10_y = np.log10(y)
    self.log10_y_mean, self.log10_y_std = log10_y.mean(), log10_y.std()

  def scale_X(self, X):
    alphas, betas = X.T
    scaled_alphas = (alphas - self.alpha_mean) / self.alpha_std
    scaled_betas = (betas - self.beta_mean) / self.beta_std
    scaled_X = np.array([scaled_alphas, scaled_betas]).T
    return scaled_X

  def scale_y(self, y):
    log10_y = np.log10(y)
    scaled_y = (log10_y - self.log10_y_mean) / self.log10_y_std
    return scaled_y

  def scale(self, dataset):
    X, y = dataset
    scaled_X = self.scale_X(X)
    scaled_y = self.scale_y(y)
    scaled_dataset = scaled_X, scaled_y
    return scaled_dataset

  def unscale_X(self, scaled_X):
    scaled_alphas, scaled_betas = scaled_X.T
    unscaled_alphas = (scaled_alphas*self.alpha_std) + self.alpha_mean
    unscaled_betas = (scaled_betas*self.beta_std) + self.beta_mean
    unscaled_X = np.array([unscaled_alphas, unscaled_betas]).T
    return unscaled_X

  def unscale_y(self, scaled_log10_y):
    unscaled_log10_y = (scaled_log10_y*self.log10_y_std) + self.log10_y_mean
    unscaled_y = 10**unscaled_log10_y
    return unscaled_y

  def unscale(self, scaled_dataset):
    scaled_X, scaled_log10_y = scaled_dataset
    unscaled_X = self.unscale_X(scaled_X)
    unscaled_y = self.unscale_y(scaled_log10_y)
    unscaled_dataset = unscaled_X, unscaled_y
    return unscaled_dataset


def prediction_error(predicted, actual):
  error = (np.abs(predicted - actual) / actual).mean()
  return error



def check__1_2__stats(alphas, betas, half_lives):
  """
  Check expected basic dataset stats.
  """
  n = len(half_lives)
  min_half_life = min(half_lives)
  max_half_life = max(half_lives)
  distinct_alphas = len(set(alphas))
  print(f"Check 1.2 (stats): {n=}, {min_half_life=}, {max_half_life=}, {distinct_alphas=}")


def check__1_3__splits(splits):
  """
  Check expected dataset splits.
  """
  train_X, _ = splits['train']
  validate_X, _ = splits['validate']
  test_X, _ = splits['test']
  train_len = len(train_X)
  validate_len = len(validate_X)
  test_len = len(test_X)
  print(f"Check 1.3 (splits): {train_len=}, {validate_len=}, {test_len=}")


def check__1_4__scaler(scaler):
  """
  Check expected scaler stats.
  """
  print(f"Check 1.4 (scaler): {scaler.alpha_mean=}, {scaler.beta_mean=}, {scaler.alpha_std=}, {scaler.beta_std=}, {scaler.log10_y_mean=}, {scaler.log10_y_std=}")


def check__1_4__unscale(splits, unscaled):
  """
  Compare original and scaled-unscaled datasets
  """
  def _delta(original_ary, unscaled_ary):
    return sum(unscaled_ary - original_ary)

  def sad(original_dataset, unscaled_dataset):
    original_X, original_y = original_dataset
    original_alphas, original_betas = original_X.T
    unscaled_X, unscaled_y = unscaled_dataset
    unscaled_alphas, unscaled_betas = unscaled_X.T
    sads = (
      abs(_delta(original_alphas, unscaled_alphas))
      +
      abs(_delta(original_betas, unscaled_betas))
      +
      abs(_delta(original_y, unscaled_y))
    )
    return sads

  train_sad = sad(splits['train'], unscaled['train'])
  validate_sad = sad(splits['validate'], unscaled['validate'])
  test_sad = sad(splits['test'], unscaled['test'])
  print(f"Check 1.4 (unscale): {train_sad=}, {validate_sad=}, {test_sad=}")


def main():
  X, y = load()
  alphas, betas = X.T
  half_lives = y
  check__1_2__stats(alphas, betas, half_lives)
  splits = split(X, y)
  check__1_3__splits(splits)
  scaler = Scaler(splits['train'])
  check__1_4__scaler(scaler)
  scaled = {key: scaler.scale(value) for key, value in splits.items()}
  unscaled = {key: scaler.unscale(value) for key, value in scaled.items()}
  check__1_4__unscale(splits, unscaled)


if __name__ == "__main__":
  main()
