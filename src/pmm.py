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


class PMM(torch.nn.Module):
  def __init__(self, size=5):
    super().__init__()
    dist = torch.distributions.Uniform(-1.0, 1.0)
    self.size = size
    self.diagonal = torch.nn.Parameter(dist.sample((self.size,)))
    self.raw = torch.nn.Parameter(dist.sample((2, self.size, self.size)))

  def forward(self, x):              # x: (N, 2)
    S = (self.raw + self.raw.transpose(-1, -2)) / 2   # symmetric, (2, n, n)
    M = torch.diag(self.diagonal) + sum(x[:,i, None, None]*S[i] for i in range(S.shape[0]))      # one matrix per point: (N, n, n)

    # M = torch.diag(self.diagonal) + x[:,0, None, None]*S[0] + x[:,1, None, None]*S[1]      # one matrix per point: (N, n, n)

    eigenvalues = torch.linalg.eigvalsh(M)          # (N, n), ascending
    middle_eigenvalue = eigenvalues[:, self.size // 2]            # middle one: (N,)
    return middle_eigenvalue


def run(builder):
  X, y = load()
  splits = split(X, y)
  scaler = Scaler(splits['train'])
  scaled = {key: scaler.scale(value) for key, value in splits.items()}
  tensors = {key: (torch.tensor(value[0]), torch.tensor(value[1])) for key, value in scaled.items()}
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
  run(builder = PMM)

