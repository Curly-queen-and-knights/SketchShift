"""A owns this file."""
from PIL import Image
import torch
from torch.utils.data import Dataset
from prepare import LABELS


def tensor(im):
    return torch.tensor(list(im.tobytes()), dtype=torch.float32).reshape(1, 32, 32) / 255


def split(root):
    train, val, test = [], [], []
    for artist in 'ABC':
        for y, label in enumerate(LABELS):
            paths = sorted((root / artist / label).glob('*.png'))
            if len(paths) != 20:
                raise ValueError(f'Expected 20 images for {artist}/{label}. Run prepare.py.')
            for i, path in enumerate(paths):
                group = test if artist == 'C' else (val if i % 5 == 4 else train)
                group.append((path, y))
    return train, val, test


def eager(rows):
    # Small reference loader. Read everything into memory up front.
    result = []
    for path, y in rows:
        with Image.open(path) as im:
            result.append((tensor(im.convert('L')), y))
    return result


class Sketches(Dataset):
    def __init__(self, rows, augment=False):
        self.rows = rows
        self.augment = augment

    def __len__(self):
        # TODO A1
        raise NotImplementedError('A1: report the number of examples')

    def __getitem__(self, index):
        # TODO A1, then A2: small random affine translation on training images.
        raise NotImplementedError('A1: load one image and label')
