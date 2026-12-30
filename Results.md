# SketchShift experiment record

## Before training

- Authors, roles and review links —
- Expected confusion and reason, one per person —
- Fixed artist assignment and collection date —
- Split audit and training grid —
- Python, torch, Pillow, hardware, commit —
- Training settings, selection rule and tie-break —
- Does each teammate consent to sharing their sketches? —

## Validation on familiar artists

| Run | Best epoch | Correct / 32 | Accuracy | Link to history and curve |
|---|---|---|---|---|
| Linear | | | | |
| CNN | | | | |
| CNN with shifts | | | | |

- CNN minus linear in percentage points —
- Shifted CNN minus CNN in percentage points —
- Selected checkpoint, reason, date and commit before test —

## Unseen artist

- Command and correct / 80 —
- Validation minus test in percentage points —
- Rows are true classes. Columns are guesses.

| Actual | Circle | Square | Triangle | Star | Recall |
|---|---|---|---|---|---|
| Circle | | | | | |
| Square | | | | | |
| Triangle | | | | | |
| Star | | | | | |

## Interpretation

- For three examples, record image ID, truth, prediction, visible feature, plausible explanation and a way to test it.
- What surprised us? What does one held-out artist leave uncertain?
- Demo link, reproduction steps and each person's contribution —
