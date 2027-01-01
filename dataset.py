"""A owns this file."""
from pathlib import Path

from PIL import Image
import torch
from torch.utils.data import Dataset
from prepare import LABELS


def tensor(im: Image.Image) -> torch.Tensor:
    return torch.tensor(list(im.tobytes()), dtype=torch.float32).reshape(1, 32, 32) / 255


def split(root: Path):
    train, val, test = [], [], []
    train: list[tuple[Path, int]]
    val: list[tuple[Path, int]]
    test: list[tuple[Path, int]]

    for artist in 'ABC':
        for y, label in enumerate(LABELS):
            paths = sorted((root / artist / label).glob('*.png'))
            if len(paths) != 20:
                raise ValueError(f'Expected 20 images for {artist}/{label}. Run prepare.py.')
            for i, path in enumerate(paths):
                group = test if artist == 'C' else (val if i % 5 == 4 else train)
                group.append((path, y))
    return train, val, test


def eager(rows: list[tuple[Path, int]]) -> list[tuple[torch.Tensor, int]]:
    # Small reference loader. Read everything into memory up front.
    result: list[tuple[torch.Tensor, int]] = []
    for path, y in rows:
        with Image.open(path) as im:
            result.append((tensor(im.convert('L')), y))
    return result


class Sketches(Dataset):
    def __init__(self, rows: list[tuple[Path, int]], augment: bool = False):
        self.rows = rows
        self.augment = augment

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        # TODO A2: small random affine translation on training images.
        
        # imporved readability by unpacking the tuple into path and label
        path, label = self.rows[index]
        return (self._open(path), label)

    def _open(self, path: Path) -> torch.Tensor:
        with Image.open(path) as im:
            im = im.convert('L')
            if self.augment:
                im = self._augment(im)
            return tensor(im)

    def _augment(self, im: Image.Image) -> Image.Image:
        # the upper bound is exclusive, so we use 3 to get a range of [-2, 2]
        dx, dy = torch.randint(-2,3, (2,)).tolist()
        return im.transform(
            im.size,
            Image.Transform.AFFINE,
            (1, 0, dx, 0, 1, dy),
            fillcolor=0
        )