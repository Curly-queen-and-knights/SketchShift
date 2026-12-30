"""B owns this file."""
from torch import nn


def build(name):
    if name == 'linear':
        return nn.Sequential(nn.Flatten(), nn.Linear(1024, 4))
    if name == 'cnn':
        # TODO B1: implement the architecture in the field guide.
        raise NotImplementedError('B1: build the CNN')
    raise ValueError(name)


def step(model, x, y, loss_fn, optimizer):
    # TODO B2: update parameters for one batch. Return a Python float.
    raise NotImplementedError('B2: implement one training step')
