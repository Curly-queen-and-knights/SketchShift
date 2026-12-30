# Release the experiment

## Freeze the comparison

Run the following only after agreeing on the data, architecture and rules in Results.md. Use the same 15 epochs, Adam, learning rate 0.003, batch size 16 and seed 42. A single seed is a time-saving compromise. The first comparison changes architecture and the second changes only augmentation.

```sh
python checks.py
python -m unittest discover
python run.py team linear --custom --report
python run.py team cnn --custom --report
python run.py team cnn --custom --augment --report
```

Record the best validation epoch and correct count for each. A single validation drawing moves accuracy by 3.125 percentage points. Treat small gaps cautiously. Select the highest validation accuracy, breaking ties in the order listed. Write the choice and commit ID before opening the test results.

## Score once

Choose **one** matching line below. The test flag loads the saved weights without retraining. Keep the report and the matching test.csv. Do not select another model after seeing this score.

```sh
python run.py team linear --custom --report --test
python run.py team cnn --custom --report --test
python run.py team cnn --custom --augment --report --test
```

Calculate validation accuracy minus test accuracy in percentage points for the chosen model. If validation is 28/32 and test is 60/80, the gap is 12.5 points. This is an illustration. Your gap also reflects sample variation and validation-based selection. It cannot establish that style caused the difference.

## Show the result

Start demo.py with the chosen file. For example, for the augmented CNN use the following command.

```sh
python demo.py runs/team-cnn-42-custom-aug/best.pt
```

Open <http://127.0.0.1:8765/>. Ignore the collection prompt during prediction. Try a centered drawing, an off-center drawing, then a completely unrelated object. Discuss why the system still names a shape. Never use a stranger's checkpoint. The server is for local use.

**90-second presentation** · A shows four sketches and explains how the split protects the experiment. B shows the two comparisons and one curve. C draws live, shows one error and states the main limitation. Give each person 30 seconds.

## Publication checklist

- A teammate can reproduce practice from a clean checkout. Include Python and package versions and the exact commands.
- Lead the repository with the question, one demo GIF or screenshot made by the team, the comparison table, the matrix, a mistake and a limitation. Credit the starter and link reviewed contributions.
- Publish drawings only with all contributors' permission. Otherwise describe the private dataset and let readers use the generator. Explain that exact human scores require the same exports.
- State who implemented each feature. Remove private exports and personal paths. Check the Git file list before publishing. Release a tagged version after review.
- Use only measured results on a résumé. A possible sentence is “Built [your component] in a three-person PyTorch project comparing linear and convolutional classifiers on 240 original sketches. Evaluated the selected model on 80 sketches from a held-out artist and found [measured finding].”

**Interview rehearsal** · What would random image splitting overestimate? Why does the model use four scores? Why can test accuracy be higher than validation? What would you measure with ten more artists? Each person answers all four questions.
