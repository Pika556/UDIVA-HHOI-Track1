#!/usr/bin/env python3
"""
score_official.py -- score a prediction against a reference using the OFFICIAL
UDIVA-HHOI recognition scoring code (verbatim, in ./official_scorer/), so the numbers
match the Codabench leaderboard exactly (all 6 metrics + the ranking mAP).

    python score_official.py --pred submission.json --ref dev_reference.json

Both files use the nested schema {verbal|nonverbal: {video: {seg: {events:[...]}}}}.
Every predicted event MUST contain a "score" field (the official validator requires it).
"""
import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "official_scorer"))

import evaluation.metrics as metrics       # noqa: E402
import evaluation.constants as C           # noqa: E402
from evaluation.evaluation_utils import collect_segments_aligned, validate_submission  # noqa: E402

# exact metric configs from official score.py
VERBAL = [
    ("utterance_type", C.UTTERANCE_TYPES, ["subject"], C.WILDCARDS["utterance_type"], "mAP_utterance-type"),
    ("utterance_type", C.UTTERANCE_TYPES, ["subject", "target", "modifier"], C.WILDCARDS["utterance_type"], "mAP_verbal"),
]
NONVERBAL = [
    ("highlevel_action", C.HIGHLEVEL_ACTIONS, ["subject"], C.WILDCARDS["highlevel_action"], "mAP_highlevel-action"),
    ("lowlevel_action", C.LOWLEVEL_ACTIONS, ["subject"], C.WILDCARDS["lowlevel_action"], "mAP_lowlevel-action"),
    ("highlevel_action", C.HIGHLEVEL_ACTIONS, ["subject", "lowlevel_action", "target", "modifier"], C.WILDCARDS["highlevel_action"], "mAP_nonverbal"),
]


def run(sub, ref, category, cfgs):
    preds, gts = collect_segments_aligned(sub, ref, category)
    out = {}
    for ck, classes, akeys, cw, name in cfgs:
        out[name] = round(metrics.evaluate_mAP(preds, gts, class_key=ck, classes=classes,
                          attribute_keys=akeys, class_wildcards=cw,
                          attribute_wildcards=C.WILDCARDS), 4)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", required=True)
    ap.add_argument("--ref", required=True)
    ap.add_argument("--no-validate", action="store_true")
    args = ap.parse_args()

    sub = json.load(open(args.pred, encoding="utf-8"))
    ref = json.load(open(args.ref, encoding="utf-8"))
    if not args.no_validate:
        validate_submission(sub)   # exits if any event lacks "score"

    scores = {}
    if "verbal" in ref:
        scores.update(run(sub, ref, "verbal", VERBAL))
    if "nonverbal" in ref:
        scores.update(run(sub, ref, "nonverbal", NONVERBAL))
    scores["mAP"] = round((scores.get("mAP_verbal", 0) + scores.get("mAP_nonverbal", 0)) / 2, 4)

    print(json.dumps(scores, indent=2))
    print("\n  RANKING mAP =", scores["mAP"],
          "  (= (mAP_verbal + mAP_nonverbal) / 2)")


if __name__ == "__main__":
    main()
