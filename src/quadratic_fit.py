#!/usr/bin/env python3

# pyright: basic

import numpy as np

from loader import load, split, Scaler, prediction_error


def features(X_scaled):
  scaled_alphas, scaled_betas = X_scaled.T
  ones = np.array([1]*len(scaled_alphas))
  F = np.column_stack([
    ones,
    scaled_alphas,
    scaled_betas,
    scaled_alphas**2,
    scaled_alphas*scaled_betas,
    scaled_betas**2,
  ])
  return F


def quadratic_fit(train_scaled):
  train_scaled_X, train_scaled_y = train_scaled
  F_train = features(train_scaled_X)
  c = np.linalg.lstsq(F_train, train_scaled_y, rcond=None)[0]
  return c


def quadratic_prediction_scaled(c, scaled_X):
  F = features(scaled_X)
  scaled_y_pred = F @ c
  return scaled_y_pred


def quadratic_prediction(c, scaled_dataset, scaler):
  scaled_X, _ = scaled_dataset
  scaled_y_pred = quadratic_prediction_scaled(c, scaled_X)
  unscaled_y_pred = scaler.unscale_y(scaled_y_pred)
  return unscaled_y_pred


def check__1_5__errors(errors):
  train_error = errors['train']
  validate_error = errors['validate']
  test_error = errors['test']
  print(f"Check 1.5 (errors): {train_error=}, {validate_error=}, {test_error=}")



def run():
  X, y = load()
  splits = split(X, y)
  scaler = Scaler(splits['train'])
  scaled = {key: scaler.scale(value) for key, value in splits.items()}
  c = quadratic_fit(scaled['train'])
  quadratic_predictions = {
    key: quadratic_prediction(c, value, scaler)
    for key, value in scaled.items()
  }
  quadratic_prediction_errors = {
    key: prediction_error(quadratic_predictions[key], splits[key][1]) for key in splits
  }
  check__1_5__errors(quadratic_prediction_errors)


if __name__ == "__main__":
  run()
