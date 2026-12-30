# Troubleshooting

Search this page for the last line of the error. Reproduce on practice first. Print one value immediately before the failing line and compare with the interface table. Change one thing and repeat the same check.

| Symptom | First check and fix | Read |
|---|---|---|
| Can't open file run.py | Run dir on Windows or ls elsewhere. Enter the extracted folder containing the .py files. | First meeting |
| No module named torch or PIL | Run `python -c "import sys; print(sys.executable)"`. Activate the same environment in terminal and editor. Install requirements using that Python. Pillow provides PIL. | Installation |
| Activation blocked in PowerShell | Use Command Prompt and the activation block, or call `.venv\Scripts\python.exe` directly for each command. | Installation |
| No matching distribution | Check Python version and 64-bit architecture. Create a fresh 3.12 environment. Use the platform selector linked above. | Installation |
| NotImplementedError | The ticket name identifies the unfinished method. Run Starter or your single test while others work. | Team board |
| Expected 20 images | Check data/practice/A/circle or the equivalent team folder. Regenerate from the correct working directory. Remove stray PNG copies from class folders. | A1 |
| Check artist and count | Verify the letter inside the export, browser-added filename suffixes and all 80 kept drawings. A partial export cannot be imported. | Collect |
| Pad lost progress | Check Downloads for an export. Unexported memory is lost on reload. Redo that session. | Collect |
| DataLoader cannot collate | Print type(ds[0][0]). Return tensor(im) and an integer. Leave workers at the default zero during debugging. | 04 |
| mat1 and mat2 shapes cannot be multiplied | Print x.shape after each layer. Keep the batch intact. Confirm padding and two pooling steps. | 00, B1 |
| Expected 1 channel or 4D input | Inspect [N,C,H,W]. Convert RGB to L. Add a batch dimension once for one sketch using unsqueeze(0). | 03 |
| Expected Long or target out of bounds | Print y.dtype, y.shape, y.min(), y.max(). Use integer indices 0 through 3 with shape [N]. | 02 |
| Different devices | Keep this project on CPU. If experimenting later, move model, inputs and targets together. | 00 |
| Loss near 1.386 and accuracy near 25% | Uniform scores give loss ln(4). Verify label order, avoid softmax before loss, inspect gradients after backward and try the fixed batch. | B2 |
| Loss becomes NaN | Check torch.isfinite(x).all(), return to Adam 0.003, then try 0.001. Confirm pixels are scaled once. | 01 |
| Training improves while validation worsens | Inspect both curves. Check that validation is fixed. Compare saved weights with the final epoch and test augmentation using validation only. | 04 |
| Matrix has four identical rows | Python list multiplication may alias inner rows. Build each row independently. | C1 |
| Good validation, poor live results | Compare stroke size, centering, polarity and class order. Verify you loaded the team checkpoint. A practice model has seen ideal geometry. | A2, 04 |
| FileNotFoundError for best.pt | Match the training flags, seed and directory. Test mode only reads existing weights. | Release |
| Missing keys or size mismatch | Use the original build function from the training commit. Rebuild the model and load its state before calling eval. | [Save/load](https://docs.pytorch.org/tutorials/beginner/basics/saveloadrun_tutorial.html) |
| Predict only missing | Start demo.py and visit the printed HTTP address. Opening the HTML directly enables collection only. | First meeting |
| Address already in use | Stop the previous demo with Ctrl+C or change 8765 in demo.py and use the new port. | First meeting |

## Three small probes

Inside the training loop, before updating, temporarily print these values on the first batch. Delete the prints after debugging.

```python
print(x.shape, x.dtype, x.min().item(), x.max().item())
print(y.shape, y.dtype, y.unique(return_counts=True))
print(model(x[:2]).shape)
```

Expected shapes are [16,1,32,32], [16] and [2,4]. An individual shuffled batch may miss a class. Check the whole split before diagnosing imbalance. If one teammate alone sees a failure, compare the commit, Python version, package versions, flags and original exports.
