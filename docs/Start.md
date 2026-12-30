# First meeting

**The question** · If the same person draws both training and test images, a model might rely on their style. How well does it handle a new person? You will measure that gap and explain one mistake. A low score with a careful explanation is a valid result.

Budget three weeks at roughly four to five hours each per week, including reading and review. Use a CPU. Keep the four classes fixed. Leave deployment, pretrained models and more classes for later.

## A 60-minute kickoff

1. **0–10 min.** Assign A, B and C. Choose C before seeing any drawings. Each person predicts which shapes will be confused and why. Write these in Results.md.
2. **10–30 min.** Everyone installs the environment and runs the practice model. Pair up if one installation stalls.
3. **30–45 min.** Make three new predictions. Draw a tiny square in a corner. Does moving it change the answer? Use that observation to propose a training transform.
4. **45–60 min.** Trace one batch together using the exercise below. Claim your first tickets and agree on a review time.

## Installation

Extract the ZIP. Open a terminal in **SketchShift**, where you can see run.py. Prefer 64-bit Python 3.12. Choose one block. The Windows block uses Command Prompt.

```bat
py -3.12 -m venv .venv
.venv\Scripts\activate.bat
```

On macOS or Linux use a supported python3 installation.

```sh
python3 -m venv .venv
source .venv/bin/activate
```

Run the activation line again in each new terminal. Then run the following in order. A CPU-specific installation for your platform is available via [PyTorch's selector](https://pytorch.org/get-started/locally/) if the default download is too large.

```sh
python -m pip install -r requirements.txt
python -c "import torch, PIL; print(torch.__version__, PIL.__version__)"
python prepare.py practice
python checks.py Starter
python run.py practice linear
python demo.py runs/practice-linear-42/best.pt
```

Expect 240 files, two passing tests, and counts of 128 / 32 / 80. The last command stays open. Go to <http://127.0.0.1:8765/>, draw with the mouse, click **Predict only**, then press Ctrl+C in the terminal. The percentages are relative model scores. Even an unknown drawing gets a top choice.

A reference CPU run with Python 3.12, PyTorch 2.16.0+cpu and Pillow 13.0.0 got 28/32 on synthetic validation at epoch 10. Scores may vary. These images come from one generator. They cannot tell you whether the model generalizes across artists.

## Everyone does this warm-up

Run `python` and paste the lines below. Predict each shape before pressing Enter.

```python
from pathlib import Path
import torch
from dataset import split, eager
from models import build
rows = split(Path("data/practice"))[0]
x, y = next(iter(torch.utils.data.DataLoader(eager(rows), batch_size=16, shuffle=True)))
print(x.shape, x.dtype, x.min(), x.max(), y.shape, y.dtype)
net = build("linear")
z = net(x)
print(z.shape, z[0], z.softmax(1)[0].sum(), z.argmax(1))
print(torch.allclose(z, x.flatten(1) @ net[1].weight.T + net[1].bias, atol=1e-5))
exit()
```

Explain the final True. Each image supplies 1,024 intensities. Each of four rows of weights forms one weighted sum plus a bias. For a single image, try `net(x[:1])` before exiting. Why does keeping the first dimension matter?

**Second warm-up, 20 minutes each.** Revisit the regression lesson by fitting `y = 0.7*x + 0.3` on 40 evenly spaced points using one Linear(1,1) layer, L1 loss and SGD. Hold out the last eight. Use a column shape, train on the first 32 and compare initial and final held-out loss. Save and reload weights. Explain why the sketch task needs a different loss. Pair-review each other's loops using chapter 01.

## Collect the real dataset

Open **pad.html** directly in a modern browser. Choose your assigned letter. Each round prompts circle, square, triangle, star. Draw a single white outline on black. Use a five-point star. Keep it visible and try different sizes, angles and positions in your own style. Avoid tracing another person's examples.

- **Clear** erases the current canvas. **Keep & next** adds it to memory. **Undo last** removes the previous saved example and clears the canvas.
- Finish 20 rounds in one sitting per person. Export at 80. Do not refresh first. Partial exports are backups for inspection only. The pad has no resume feature.
- Share the three exports privately with teammates. Place A.json, B.json and C.json beside prepare.py. Confirm filename and selected letter agree. Run `python prepare.py team`. Keep the originals somewhere safe.
- Each artist checks their own labels during collection. If the importer flags a duplicate, inspect the named row and redraw that session if necessary. Before training, inspect a grid from A and B. Freeze the exports. Keep C's examples out of model design, including visual tuning.

**Partition** · Per class, files 04, 09, 14 and 19 from each of A and B go to validation. The other 16 from each go to training. All 20 from C go to test. That gives 32 / 8 / 20 per class. Validation measures familiar styles. Test measures one unfamiliar style. One person is far too few to estimate performance for the public.
