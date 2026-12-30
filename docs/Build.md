# Build guide

Use the chapter links as a lookup table. Search within the chapter for the phrases in the middle column. Try the checkpoint before reading the entire chapter again.

| Course | Find on page | Check your understanding |
|---|---|---|
| [00 Fundamentals](https://www.learnpytorch.io/00_pytorch_fundamentals/) | matrix multiplication, reshaping, reproducibility | Explain why flatten starts at dimension 1. Predict the result of stacking 16 images. |
| [01 Workflow](https://www.learnpytorch.io/01_pytorch_workflow/) | training loop, saving, loading | Fit the warm-up line. Explain what survives a checkpoint reload. |
| [02 Classification](https://www.learnpytorch.io/02_pytorch_classification/) | non-linearity, multi-class, logits | Compare two-class and four-class targets. Decode a row of scores by hand. |
| [03 Computer vision](https://www.learnpytorch.io/03_pytorch_computer_vision/) | DataLoader, Conv2d, MaxPool2d, confusion matrix | Trace one batch through the CNN. Identify its most common error. |
| [04 Custom datasets](https://www.learnpytorch.io/04_pytorch_custom_datasets/) | custom Dataset, data augmentation, loss curves, custom image | Load a PNG, inspect the transform, then draw a fresh example. |
| [05 Going modular](https://www.learnpytorch.io/05_pytorch_going_modular/) | scripts, modules | Follow the imports from run.py. Explain why the demo can reuse build and tensor. |

## Interface everyone agrees on

| Object | Expected contract |
|---|---|
| Example | A pair of a float32 tensor [1,32,32] in [0,1] and a Python integer from 0 to 3 |
| Labels | 0 circle, 1 square, 2 triangle, 3 star. Always use prepare.LABELS. |
| Batch | x [N,1,32,32], y int64 [N]. DataLoader stacks samples and converts integer labels. |
| Network | [N,4] raw scores, called logits. The top column is the guess. |
| Training step | Update parameters once and return the batch mean loss as a float. |
| Evaluation | One row per image. Keep the loader ordered so each prediction matches its file. |

## A · From PNG to tensor

**A1.** In dataset.py, read split and eager first. Each row already holds a path and an integer. The dataset length is the number of rows. Fetch only the requested row in `__getitem__`. Open the file in a context manager, convert to Pillow mode L, and use the provided tensor helper. Returning the image path or a Pillow object will break batching. Compare one sample to eager. Why is loading on demand useful for a million images?

**A2.** When augment is true, sample two independent integers from −2 through +2 with torch.randint. Its upper bound is exclusive. Apply Pillow's affine transform with coefficients `(1,0,dx,0,1,dy)`, unchanged size and black fill. Pillow maps output coordinates back to source coordinates, so a positive dx moves visible ink left. Convert to tensor afterwards. Avoid circular wraparound. Test one index repeatedly with augmentation off and then on. Inspect cropped stars. If the transform removes identifying information, record the risk.

For a quick grid use Pillow's Image.new and paste. Make a 128×64 grayscale canvas, put one sample from each class on top and its shifted partner below. Multiply each tensor by 255, convert to byte, flatten to a list, then use `Image.frombytes("L", (32,32), bytes(values))`. Enlarge the entire grid before saving it.

[Dataset tutorial](https://docs.pytorch.org/tutorials/beginner/basics/data_tutorial.html) · [Pillow Image methods](https://pillow.readthedocs.io/en/stable/reference/Image.html)

## B · From pixels to four scores

**B1.** Implement the cnn case of build with nn.Sequential. Each convolution uses a 3×3 kernel, stride 1 and padding 1. Each pool uses size and stride 2. ReLU lets the network learn nonlinear boundaries.

| Stage | Per-example output | Reason |
|---|---|---|
| Input | 1 × 32 × 32 | One brightness channel |
| Conv → ReLU → pool | 8 × 16 × 16 | Eight feature maps, half the width and height |
| Conv → ReLU → pool | 16 × 8 × 8 | Learn combinations of earlier features |
| Flatten | 1,024 | Preserve batch dimension |
| Linear | 4 | One score per class |

A convolution has `out_channels * (in_channels * kernel_area + 1)` parameters with bias. Check with `sum(p.numel() for p in model.parameters() if p.requires_grad)`. Expect 4,100 for linear and 5,348 for this CNN.

**B2.** Close run.py for your first attempt. Clear old gradients, run the model, calculate cross entropy, backpropagate, apply an optimizer step, return the scalar value. Cross entropy expects raw scores. For display, softmax across dimension 1. Compare your attempt with reference_step. For the extra test, use identical model copies with SGD, preload huge gradients on one, run both on the same batch, then compare their weights. If they differ, check gradient clearing.

**Can it memorize?** Use the first four training examples of each class, stacked into one batch. Disable augmentation. Run 100 updates on that same batch with Adam at 0.003. Print loss and accuracy every ten steps. If it cannot approach perfect accuracy, inspect labels, learning rate, gradient values and optimizer parameters. Memorizing 16 samples only checks whether learning works.

[Conv2d dimensions](https://docs.pytorch.org/docs/stable/generated/torch.nn.Conv2d.html) · [Optimization](https://docs.pytorch.org/tutorials/beginner/basics/optimization_tutorial.html) · [Cross entropy](https://docs.pytorch.org/docs/stable/generated/torch.nn.CrossEntropyLoss.html)

## C · From guesses to evidence

**C1.** Use four independent rows of four zeros. For each pair, increment the true row and guessed column. For example, two genuine stars classified as circles increment row 3, column 0 twice. The sum of every cell must equal the dataset size. The diagonal sum divided by that size must match the runner's accuracy.

**C2.** Recall asks what fraction of real examples of a class were recognized. For triangle row `[1,2,5,0]`, recall is 5/8. Return None for a row with no examples. A column denominator answers a different question, precision. Look for an asymmetric error and explain why it might occur.

Open history.csv in a spreadsheet. Select epoch, train_loss and val_loss. Insert a two-series line chart with epoch on the horizontal axis and loss on the vertical axis. Mark the saved epoch using val_accuracy. The checkpoint uses the earliest highest accuracy, which may differ from the lowest validation loss. Save the chart with the run name. Compare three wrong predictions in val.csv with correctly classified drawings of the same class. Describe what you see separately from what you suspect.

[Confusion matrix convention](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.confusion_matrix.html) · [Recall definition](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.recall_score.html)

## Practice integration

```sh
python checks.py A
python checks.py B
python checks.py C
python checks.py
python run.py practice linear --custom --report
python run.py practice cnn --custom --report
python run.py practice cnn --custom --augment --report
```

All eight checks should now pass. Compare the linear validation predictions with and without --custom at the same seed. A difference suggests preprocessing or ordering has changed. Check the output directory printed by each command. A run with identical dataset, architecture, seed and flags replaces its previous history and weights, even if you changed the epoch count. Copy anything you want to keep first. Re-running prepare replaces the corresponding generated images, so keep practice and team separate.
