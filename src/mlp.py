#!/usr/bin/env python3

# pyright: basic

import copy

import torch

from loader import load, split, Scaler, prediction_error
from torch_trainer import trainer


SEED = 0
LR = 0.01
STEPS = 5000
EVERY = 100
RESTARTS = 5
torch.set_default_dtype(torch.float64)
torch.set_num_threads(1)


def build_model():
  model = torch.nn.Sequential(
    torch.nn.Linear(2, 32),
    torch.nn.Tanh(),
    torch.nn.Linear(32, 32),
    torch.nn.Tanh(),
    torch.nn.Linear(32, 1),
  )
  return model


def run(builder):
  X, y = load()
  splits = split(X, y)
  scaler = Scaler(splits['train'])
  scaled = {key: scaler.scale(value) for key, value in splits.items()}
  tensors = {key: (torch.tensor(value[0]), torch.tensor(value[1])) for key, value in scaled.items()}
  # best_result = trainer(tensors, builder)
  best_result = trainer(tensors, builder, SEED, LR, STEPS, EVERY, RESTARTS)
  best_state = best_result['best_state']
  model = builder()
  for dataset_name, dataset in tensors.items():
    model.load_state_dict(best_state)
    scaled_X, _ = dataset
    with torch.no_grad():
      scaled_predicted_y = model(scaled_X).squeeze()
      predicted_y = scaler.unscale_y(scaled_predicted_y)
      _, actual_y = splits[dataset_name]
      error = prediction_error(predicted_y, actual_y)
      print(f"{dataset_name=}, {error=}")


if __name__ == "__main__":
  run(build_model)

