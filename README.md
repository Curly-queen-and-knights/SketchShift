# SketchShift

**Can a model recognize a shape drawn by someone it has never learned from?**

Three friends draw 240 sketches. Two supply the training and validation examples. The third is the unseen artist. Compare a linear classifier with a small convolutional network, then test whether shifting images slightly during training helps. Finish with a drawing pad that responds to a fresh sketch.

**Start here** · Open **FieldGuide.html** in a browser for the indexed handbook. The editable chapters are [Setup](docs/Start.md), [Team board](docs/Board.md), [Build guide](docs/Build.md), [Troubleshooting](docs/Help.md) and [Release](docs/Release.md). Use [Results.md](Results.md) as your lab record.

## First run

From this directory, in an activated Python 3.11 or 3.12 environment, run these commands one line at a time.

```sh
python -m pip install -r requirements.txt
python prepare.py practice
python checks.py Starter
python run.py practice linear
python demo.py runs/practice-linear-42/best.pt
```

Open <http://127.0.0.1:8765/> and draw. Use **Predict only**. Stop the server with Ctrl+C.

## Project status

This is a training repository. The practice generator, collector, linear model, training runner and local demo are supplied. Your team owns the six TODOs in dataset.py, models.py and metrics.py, the experiment, extra tests and the findings. Only the Starter suite should pass on day one. Keep the rescue notes outside your public repository. Replace this status section with a result, a failure example and a reproduction command before publishing.
