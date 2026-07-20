# BigBoat — ChaLearn UDIVA-HHOI Challenge (ECCV 2026), Track 1

Code for the Track 1 (Multimodal Exocentric Event Recognition) submission of team **BigBoat**
(CodaBench user `bigboat`, submission ID 843894).

Leaderboard: rank **2**, `mAP = 0.0097` (verbal 0.0047, non-verbal 0.0148).

> No dataset files are redistributed here. Paths below refer to the official UDIVA-HHOI release.

## Method

A frequency prior over complete event tuples. No training, no model, no GPU.

**1. Prior estimation.** Each annotation in the 21 development sessions is converted to the
submission tuple format and counted:

- verbal: `(subject, utterance_type, target, modifier)`
- non-verbal: `(subject, highlevel_action, lowlevel_action, target, modifier)`
- `target` = comma-join of `target_filtered`, duplicates preserved (e.g. `brick_3023,brick_3660`)
- non-verbal events with `high_level_action == "unintentional"` are dropped
- `high_level_action` / `low_level_action` are renamed to `highlevel_action` / `lowlevel_action`
- duplicate tuples within a segment are collapsed

Result: 1,746 distinct verbal and 3,062 distinct non-verbal tuples over 15,866 events.

**2. Inference.** For every 2-second evaluation segment, emit the top-`K` most frequent tuples of
each branch with `score = count / max_count`. The submitted entry used `K = 300` for both branches.
The emitted set is identical for every segment; only the confidence ordering is used by the metric.

No test-time input is read: no video, audio, transcripts, or metadata — only the segment layout
from the submission template.

## Requirements

Python 3.8+, standard library only. Nothing to install. (`Dockerfile` provided if a pinned
environment is preferred.)

## Inputs

| Path | Description |
|---|---|
| `<HHOI>/development/annotated_sessions/annotations/*.json` | 21 annotated development sessions |
| `<HHOI>/test/recognition_template.json` | Track-1 submission template |

## Reproducing the submission

```bash
python make_submission_prior.py \
  --ann-dir  <HHOI>/development/annotated_sessions/annotations \
  --template <HHOI>/test/recognition_template.json \
  --topk-v 300 --topk-nv 300 \
  --out submission.json
```

Runs in a few seconds on CPU and is deterministic — the output is byte-identical across runs:

```bash
md5sum submission.json    # 4e440bb39aa54f603ef255dc1886e24f
```

Package for Codabench (a single JSON inside the zip):

```bash
python -c "import zipfile; zipfile.ZipFile('submission.zip','w',zipfile.ZIP_DEFLATED).write('submission.json','predictions.json')"
```

## Validation (how `K` was chosen)

`build_reference.py` rebuilds segment-level ground truth from the spotting annotations; it
reproduces the starting kit's `reference.json` exactly for sessions `001080` and `181182`.
`official_scorer/` is the organizers' scoring program, included verbatim, and `score_official.py`
wraps it.

`K` was selected on 6 held-out sessions, with the prior estimated on the remaining 15 only:

```bash
# ground truth + empty template for the held-out sessions
python build_reference.py \
  --ann-dir <HHOI>/development/annotated_sessions/annotations \
  --sessions 001080,043079,086087,114166,151165,181182 \
  --out-ref dev_ref.json --out-template dev_tmpl.json

# prior estimated WITHOUT those 6 sessions
# (copy the other 15 annotation json files into <subset-dir> first)
python make_submission_prior.py --ann-dir <subset-dir> \
  --template dev_tmpl.json --topk-v 300 --topk-nv 300 --out dev_pred.json

# score with the official code
python score_official.py --pred dev_pred.json --ref dev_ref.json
```

## Layout

```
make_submission_prior.py   # the submitted method
build_reference.py         # segment-level ground-truth reconstruction
score_official.py          # wrapper around the official scorer
official_scorer/           # organizers' scoring program, verbatim
```
