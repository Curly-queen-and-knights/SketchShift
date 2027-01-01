from collections import defaultdict

from dataset import Sketches, split
from pathlib import Path
import matplotlib.pyplot as plt


train, val, test = split(Path('data') / 'practice')

original = Sketches(train, augment=False)
augmented = Sketches(train, augment=True)

fig, axes = plt.subplots(4, 2, figsize=(10, 5))
fig.subplots_adjust(hspace=0.5, wspace=0)

indices = defaultdict(int)

for idx, (_, label) in enumerate(train):
    indices[label] = idx
    

for i in range(4):

    idx = indices[i]

    original_image, label = original[idx]
    augmented_image, label = augmented[idx]


    axes[i][0].imshow(original_image.squeeze(), cmap='gray')
    axes[i][0].set_title('Original Image')
    axes[i][0].axis('off')

    axes[i][1].imshow(augmented_image.squeeze(), cmap='gray')
    axes[i][1].set_title('Augmented Image')
    axes[i][1].axis('off')

fig.tight_layout()
fig.savefig('augmented_vs_original.png')
plt.close(fig)