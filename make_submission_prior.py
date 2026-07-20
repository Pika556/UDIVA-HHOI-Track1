#!/usr/bin/env python3
"""
make_submission_prior.py  --  HHOI Track 1 (Multimodal Exocentric Event Recognition)

v0 baseline: model-FREE. Fills the recognition template with the most frequent
event tuples mined from the training annotations, ranked by frequency as the
confidence score. Purpose: get a VALID submission on the board and de-risk the
submit->score loop (schema + confidence key) BEFORE spending any GPU.

Submission schema (confirmed from starting_kit recognition reference.json):
  { "verbal":    {sess: {s_XXXX: {t_b,t_e, events:[ {subject,utterance_type,target,modifier, <SCORE_KEY>}... ]}}},
    "nonverbal": {sess: {s_XXXX: {t_b,t_e, events:[ {subject,highlevel_action,lowlevel_action,target,modifier, <SCORE_KEY>}... ]}}} }

NOTE on the annotation->submission key rename for NV:
  annotation: high_level_action / low_level_action
  submission: highlevel_action  / lowlevel_action
NOTE on target: submission target is a SINGLE string = ",".join(target_filtered)
  (verified against the official reference; duplicates kept, no #occurrence, no colour).

The confidence field MUST be named "score": the official validate_submission() rejects any
event without it (evaluation_utils.py). Do not rename it.
"""
import argparse
import glob
import json
import os
from collections import Counter

SCORE_KEY = "score"   # required verbatim by the official validate_submission()


def mine_tuples(ann_dir):
    """Read every <session>.json of training annotations, return frequency counters
    of verbal and non-verbal submission tuples."""
    V, N = Counter(), Counter()
    files = sorted(glob.glob(os.path.join(ann_dir, "*.json")))
    if not files:
        raise SystemExit(f"[error] no annotation json under {ann_dir}")
    for f in files:
        d = json.load(open(f, encoding="utf-8"))
        for a in d.get("annotations", []):
            tf = a.get("target_filtered") or ["none"]
            tgt = ",".join(tf) if tf else "none"
            if a["act"] == "V":
                V[(a["subject"], a["utterance_type"], tgt, a["modifier"])] += 1
            else:
                h = a["high_level_action"]
                if h == "unintentional":     # spec: unintentional drops are not evaluated
                    continue
                N[(a["subject"], h, a["low_level_action"], tgt, a["modifier"])] += 1
    return V, N, len(files)


def topk_events(counter, k, kind):
    """Return list of (event_dict_without_score, normalized_conf) for the top-k tuples."""
    if not counter:
        return []
    top = counter.most_common(k)
    maxc = top[0][1]
    out = []
    for tup, c in top:
        conf = round(c / maxc, 6)
        if kind == "verbal":
            subj, utt, tgt, mod = tup
            ev = {"subject": subj, "utterance_type": utt, "target": tgt, "modifier": mod}
        else:
            subj, h, l, tgt, mod = tup
            ev = {"subject": subj, "highlevel_action": h, "lowlevel_action": l,
                  "target": tgt, "modifier": mod}
        out.append((ev, conf))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ann-dir", default="/mnt/fast/nobackup/scratch4weeks/ll01557/"
                    "datasets/HHOI/development/annotated_sessions/annotations",
                    help="folder of training <session>.json annotation files")
    ap.add_argument("--template", default="/mnt/fast/nobackup/scratch4weeks/ll01557/"
                    "datasets/HHOI/test/recognition_template.json")
    ap.add_argument("--out", default="submission_prior.json")
    ap.add_argument("--topk-v", type=int, default=40, help="verbal tuples per segment")
    ap.add_argument("--topk-nv", type=int, default=30, help="nonverbal tuples per segment")
    ap.add_argument("--score-key", default=SCORE_KEY)
    args = ap.parse_args()

    V, N, nsess = mine_tuples(args.ann_dir)
    print(f"[mine] {nsess} training sessions | verbal tuples={len(V)} | nv tuples={len(N)}")

    v_top = topk_events(V, args.topk_v, "verbal")
    n_top = topk_events(N, args.topk_nv, "nonverbal")

    sub = json.load(open(args.template, encoding="utf-8"))
    n_written = Counter()
    for branch, top in (("verbal", v_top), ("nonverbal", n_top)):
        if branch not in sub:
            print(f"[warn] template has no '{branch}' block, skipping")
            continue
        for sess, segs in sub[branch].items():
            for sname, seg in segs.items():
                evs = []
                for ev, conf in top:
                    e = dict(ev)
                    e[args.score_key] = conf
                    evs.append(e)
                seg["events"] = evs
                n_written[branch] += len(evs)

    json.dump(sub, open(args.out, "w", encoding="utf-8"), ensure_ascii=False)
    print(f"[write] {args.out}")
    print(f"        verbal events written   : {n_written['verbal']}")
    print(f"        nonverbal events written : {n_written['nonverbal']}")
    print(f"        score key = '{args.score_key}'")


if __name__ == "__main__":
    main()
