import unittest
from pathlib import Path
from collections import Counter

import torch

from dataset import Sketches, split


class TestDatasetSplit(unittest.TestCase):

    def setUp(self):
        self.train, self.val, self.test = split(
            Path("data/practice")
        )

    def test_dataset_sizes(self):
        self.assertEqual(len(self.train), 128)
        self.assertEqual(len(self.val), 32)
        self.assertEqual(len(self.test), 80)
        

    def test_class_distribution(self):
        train_counts = Counter(label for _, label in self.train)
        self.assertEqual(train_counts, {label: 32 for label in range(4)})
        val_counts = Counter(label for _, label in self.val)
        self.assertEqual(val_counts, {label: 8 for label in range(4)})
        test_counts = Counter(label for _, label in self.test)
        self.assertEqual(test_counts, {label: 20 for label in range(4)})

    def test_no_overlap(self):
        train_paths = set(path for path, _ in self.train)
        val_paths = set(path for path, _ in self.val)
        test_paths = set(path for path, _ in self.test)
        # it checkes that no duplicates exist across and with in the three sets
        # imagine the three sets as three circles in a venn diagram, this checks that there is no overlap between any of the circles and that the total number of unique paths is equal to the sum of the lengths of the three sets
        self.assertEqual(len(train_paths | val_paths | test_paths),
                          len(self.train) + len(self.val) + len(self.test))

    def test_artist_separation(self):
        train_artists = set(path.parent.parent.name for path, _ in self.train)
        val_artists = set(path.parent.parent.name for path, _ in self.val)
        test_artists = set(path.parent.parent.name for path, _ in self.test)
        self.assertEqual(train_artists, {"A", "B"})
        self.assertEqual(val_artists, {"A", "B"})
        self.assertEqual(test_artists, {"C"})


class TestValidation(unittest.TestCase):

    def test_validation_is_deterministic(self):
        train1, val1, test1 = split(Path("data/practice"))
        train2, val2, test2 = split(Path("data/practice"))
        self.assertEqual(train1, train2)
        self.assertEqual(val1, val2)
        self.assertEqual(test1, test2)

        dataset = Sketches(val1, augment=False)
        for i in range(len(dataset)):
            img1, label1 = dataset[i]
            img2, label2 = dataset[i]
            self.assertTrue(torch.equal(img1, img2))
            self.assertEqual(label1, label2)


if __name__ == "__main__":
    unittest.main()