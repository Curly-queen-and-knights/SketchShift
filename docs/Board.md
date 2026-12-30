# Team board

Copy each row into a GitHub issue or check it off in a shared copy. **Ready → In progress → Review → Done**. Keep one coding ticket active per person. The hour estimates exclude individual reading. Each person also draws, runs the baseline, reviews two changes and demonstrates one failure.

| Week / ID | Owner | Work and estimated time | Evidence required for review |
|---|---|---|---|
| 1 · A1 | A | Implement lazy loading in dataset.py, 2 h | `python checks.py A.test_dataset` passes. Show one batch with labels. |
| 1 · B1 | B | Assemble the CNN in models.py, 2 h | `python checks.py B.test_shapes` passes. Explain every size and count trainable parameters. |
| 1 · C1 | C | Build confusion counts in metrics.py, 2 h | `python checks.py C.test_counts` passes. Hand-check an asymmetric example. |
| 2 · A2 | A | Translate training inputs and audit the split, 3 h | A suite passes. Export an original/shifted grid. Add a test proving validation repeats exactly. |
| 2 · B2 | B | Write the update step and debug learning, 3 h | B suite passes. Overfit a fixed balanced batch and record the loss change. Add a test for ignored gradients. |
| 2 · C2 | C | Compute recall and visualize errors, 3 h | C suite passes. Add a perfect-classification test. Plot baseline training and validation loss from CSV. |
| 3 · A3 | A | Freeze data and run baseline, 2 h | Record counts, seed, validation score and a reproducible data recipe. Reproduce B's run. |
| 3 · B3 | B | Compare CNN with and without shifts, 2 h | Same split, budget and seed. Report both scores and explain the gap. Reproduce C's chart. |
| 3 · C3 | C | Run the chosen checkpoint once on C, 2 h | Record correct count, matrix, class recalls and three mistakes if available. Reproduce A's data checks. |
| 3 · R1 | All | Release and present, 1–2 h | Fresh setup works, all tests pass, results reviewed and each person can explain the entire pipeline. |

## Handoffs

A1, B1 and C1 can start immediately using practice data or small inputs. A2 depends only on A1. B2 can use the eager loader until A finishes. C2 can plot the linear history immediately. Merge all six changes before the final comparison. C3 waits for a written model choice.

**Review rotation** · B reviews A, C reviews B, A reviews C. In week two reverse the arrows. The reviewer runs the check, asks why one line works, and suggests a failure case. Each person then explains the module they reviewed to the third person. Rotate who shares their screen.

## Git routine

One person creates an empty repository and shares access. Upload the contents of SketchShift, including .gitignore. Leave private exports, runs and the rescue appendix out. Each teammate clones that repository. For example, A starts from a clean main branch.

```sh
git switch main
git pull --ff-only
git switch -c a1-dataset
python checks.py A.test_dataset
git add dataset.py
git commit -m "Load one grayscale sketch per request"
git push -u origin a1-dataset
```

Edit the file before running the check. Open a pull request with the ticket number, what changed, the command and output, one uncertainty and a reviewer. Give new tests unique names such as test_a.py. Run them with `python -m unittest discover` as well as checks.py. Merge after review. [GitHub practice guide](https://docs.github.com/en/get-started/start-your-journey/hello-world).

**When blocked for 25 minutes**, send the team the exact command, last exception line, smallest input that fails, expected and actual shapes, and one attempted fix. Pair for 15 minutes. If still blocked, open only that ticket in the rescue appendix. Close it and rebuild the idea from memory.

**If time slips**, drop the augmentation comparison and use the unaugmented CNN. Leave A2 marked deferred and run the individual checks except A.test_augmentation. Keep the outsider evaluation, baseline and failure analysis. If time remains, rotate the held-out artist through all three roles with a pre-agreed configuration and report each fold separately.
