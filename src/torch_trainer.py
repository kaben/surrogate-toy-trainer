#!/usr/bin/env python3

# pyright: basic

import copy

import torch

from loader import load, split, Scaler, prediction_error


SEED = 0
LR = 0.01
STEPS = 5000
EVERY = 100
RESTARTS = 5


def build_model():
  model = torch.nn.Sequential(
    torch.nn.Linear(2, 32),
    torch.nn.Tanh(),
    torch.nn.Linear(32, 32),
    torch.nn.Tanh(),
    torch.nn.Linear(32, 1),
  )
  return model


def train(
  model,
  train_dataset,
  validate_dataset,
  lr = None,
  steps = None,
  every = None,
):
  lr = lr or LR
  steps = steps or STEPS
  every = every or EVERY

  train_X, train_y = train_dataset
  validate_X, validate_y = validate_dataset
  snapshots = []
  best_loss = torch.inf
  optimizer = torch.optim.Adam(model.parameters(), lr=lr)
  
  for step in range(steps):
    optimizer.zero_grad()
    train_loss = ((model(train_X).squeeze() - train_y)**2).mean()
    train_loss.backward()
    optimizer.step()

    if not step % every:
      with torch.no_grad():
        validate_loss = ((model(validate_X).squeeze() - validate_y)**2).mean()
      snapshot = dict(step = step, train_loss = train_loss, validate_loss = validate_loss)
      snapshots.append(snapshot)
      print(f"{snapshot}")
      if validate_loss < best_loss:
        best_loss = validate_loss
        best_step = step
        best_state = copy.deepcopy(model.state_dict())

  return dict(
    snapshots = snapshots,
    best_step = best_step,
    best_loss = best_loss,
    best_state = best_state,
  )


def trainer(
  tensors,
  builder = None,
  seed = None,
  lr = None,
  steps = None,
  every = None,
  restarts = None,
):
  builder = builder or build_model
  seed = seed or SEED
  lr = lr or LR
  steps = steps or STEPS
  every = every or EVERY
  restarts = restarts or RESTARTS

  train_dataset = tensors['train']
  validate_dataset = tensors['validate']
  best_loss = torch.inf
  for i in range(restarts):
    # seed = SEED + i
    torch.manual_seed(seed + i)
    model = builder()
    result = train(
      model,
      train_dataset = train_dataset,
      validate_dataset = validate_dataset,
      lr = lr,
      steps = steps,
      every = every,
    )
    result['seed'] = seed + i
    if result['best_loss'] < best_loss:
      best_loss = result['best_loss']
      best_result = result
  return best_result


def run(builder):
  seed = 0
  lr = 0.01
  steps = 5000
  every = 100
  restarts = 5
  X, y = load()
  splits = split(X, y)
  scaler = Scaler(splits['train'])
  scaled = {key: scaler.scale(value) for key, value in splits.items()}
  tensors = {key: (torch.tensor(value[0]), torch.tensor(value[1])) for key, value in scaled.items()}
  best_result = trainer(tensors, builder, seed, lr, steps, every, restarts)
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
  run(builder = build_model)
