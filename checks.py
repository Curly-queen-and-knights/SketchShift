"""Run one suite with python checks.py A (or B, C, Starter)."""
import unittest
from pathlib import Path
import torch
from torch import nn
from dataset import split, Sketches, eager
from models import build, step
from metrics import confusion, recalls
from run import reference_step, evaluate

torch.set_num_threads(2)
torch.manual_seed(42)


class Starter(unittest.TestCase):
    def test_partition(self):
        parts = split(Path('data/practice'))
        self.assertEqual(list(map(len, parts)), [128, 32, 80])
        self.assertEqual(len({p for rows in parts for p, _ in rows}), 240)
        for group, rows in enumerate(parts):
            for path, _ in rows:
                self.assertEqual(path.parent.parent.name == 'C', group == 2)

    def test_batch(self):
        x, y = next(iter(torch.utils.data.DataLoader(eager(split(Path('data/practice'))[0]), 16)))
        model = build('linear')
        self.assertEqual(tuple(model(x).shape), (16, 4))
        loss = nn.CrossEntropyLoss()
        reference_step(model, x, y, loss, torch.optim.Adam(model.parameters()))
        self.assertEqual(evaluate(model, [(x, y)], loss)[2], y.tolist())


class A(unittest.TestCase):
    def test_dataset(self):
        rows = split(Path('data/practice'))[0]
        ds = Sketches(rows)
        self.assertEqual(len(ds), 128)
        for i, (ref, y) in enumerate(eager(rows)):
            x, label = ds[i]
            self.assertEqual(label, y)
            self.assertEqual(x.dtype, torch.float32)
            torch.testing.assert_close(x, ref)

    def test_augmentation(self):
        rows = split(Path('data/practice'))[0]
        ds = Sketches(rows, True)
        ref, y = eager(rows[:1])[0]
        changed = False
        for _ in range(12):
            x, label = ds[0]
            self.assertEqual((x.shape, label), (ref.shape, y))
            self.assertTrue(0 <= x.min() <= x.max() <= 1)
            changed |= not torch.equal(ref, x)
        self.assertTrue(changed, 'Training transform never changed an image')


class B(unittest.TestCase):
    def test_shapes(self):
        model = build('cnn')
        self.assertTrue(any(isinstance(m, nn.Conv2d) for m in model.modules()))
        for n in (1, 16):
            self.assertEqual(tuple(model(torch.randn(n, 1, 32, 32)).shape), (n, 4))

    def test_update(self):
        model = build('linear')
        before = model[1].weight.detach().clone()
        x, y = torch.rand(8, 1, 32, 32), torch.arange(8) % 4
        value = step(model, x, y, nn.CrossEntropyLoss(), torch.optim.Adam(model.parameters()))
        self.assertIsInstance(value, float)
        self.assertTrue(value > 0)
        self.assertFalse(torch.equal(before, model[1].weight))


class C(unittest.TestCase):
    def test_counts(self):
        m = confusion([0, 0, 1, 3], [0, 2, 2, 3])
        self.assertEqual(m, [[1,0,1,0], [0,0,1,0], [0,0,0,0], [0,0,0,1]])
        self.assertEqual(confusion([], []), [[0]*4 for _ in range(4)])

    def test_recalls(self):
        m = [[2,0,1,1], [1,0,0,0], [0]*4, [0,0,0,3]]
        self.assertEqual(recalls(m), [.5, 0., None, 1.])


if __name__ == '__main__':
    unittest.main(verbosity=2)
