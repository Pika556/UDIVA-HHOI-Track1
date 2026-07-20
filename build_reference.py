#!/usr/bin/env python3
"""
build_reference.py  --  convert spotting annotations -> segment-level GT reference
                        (+ an empty prediction template), for LOCAL dev scoring.

The conversion rule was reverse-engineered and verified to reproduce the official
starting_kit recognition reference.json EXACTLY for sessions 001080 and 181182
(verbal + nonverbal, 0 diff):
  * 2s grid segments [0,2),[2,4),...; last segment clipped to the video end
    (= max annotation end time). n_segments = ceil(max_end / 2).
  * an event is written into every segment its [start,end] overlaps (tb < end and start < te).
  * target = ",".join(target_filtered)  (duplicates kept).
  * nonverbal high_level_action == 'unintentional' is dropped (spec: not evaluated).
  * verbal from act=='V', nonverbal from act=='NV'; deduped per segment.

Usage:
    python build_reference.py --ann-dir <annotations> --sessions 001080,181182 \
        --out-ref dev_reference.json --out-template dev_template.json
Omit --sessions to use every *.json in --ann-dir.
"""
import argparse
import glob
import json
import math
import os


def event_target(a):
    tf = a.get("target_filtered") or ["none"]
    return ",".join(tf) if tf else "none"


def build_session(ann):
    """ann = list of annotation events -> (verbal_dict, nonverbal_dict) keyed by s_XXXX."""
    max_end = max((a["end"] for a in ann), default=0.0)
    nseg = max(1, math.ceil(max_end / 2.0))
    segs = []
    for i in range(nseg):
        tb = 2.0 * i
        te = min(2.0 * (i + 1), round(max_end, 3)) if i == nseg - 1 else 2.0 * (i + 1)
        segs.append((f"s_{i+1:04d}", tb, te))

    verbal = {s: {"t_b": tb, "t_e": te, "events": []} for s, tb, te in segs}
    nonverbal = {s: {"t_b": tb, "t_e": te, "events": []} for s, tb, te in segs}
    vseen = {s: set() for s, _, _ in segs}
    nseen = {s: set() for s, _, _ in segs}

    for a in ann:
        tgt = event_target(a)
        for s, tb, te in segs:
            if not (tb < a["end"] and a["start"] < te):
                continue
            if a["act"] == "V":
                key = (a["subject"], a["utterance_type"], tgt, a["modifier"])
                if key in vseen[s]:
                    continue
                vseen[s].add(key)
                verbal[s]["events"].append({
                    "subject": a["subject"], "utterance_type": a["utterance_type"],
                    "target": tgt, "modifier": a["modifier"]})
            else:
                if a["high_level_action"] == "unintentional":
                    continue
                key = (a["subject"], a["high_level_action"], a["low_level_action"], tgt,
                       a["modifier"])
                if key in nseen[s]:
                    continue
                nseen[s].add(key)
                nonverbal[s]["events"].append({
                    "subject": a["subject"], "highlevel_action": a["high_level_action"],
                    "lowlevel_action": a["low_level_action"], "target": tgt,
                    "modifier": a["modifier"]})
    return verbal, nonverbal


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ann-dir", required=True, help="folder of <session>.json spotting annotations")
    ap.add_argument("--sessions", default="", help="comma list; empty = all in ann-dir")
    ap.add_argument("--out-ref", default="dev_reference.json")
    ap.add_argument("--out-template", default="dev_template.json")
    args = ap.parse_args()

    if args.sessions:
        sess_ids = [s.strip() for s in args.sessions.split(",") if s.strip()]
    else:
        sess_ids = [os.path.splitext(os.path.basename(p))[0]
                    for p in sorted(glob.glob(os.path.join(args.ann_dir, "*.json")))]

    ref = {"verbal": {}, "nonverbal": {}}
    tmpl = {"verbal": {}, "nonverbal": {}}
    for sid in sess_ids:
        path = os.path.join(args.ann_dir, f"{sid}.json")
        ann = json.load(open(path, encoding="utf-8"))["annotations"]
        v, n = build_session(ann)
        ref["verbal"][sid], ref["nonverbal"][sid] = v, n
        # template = same layout, empty events
        tmpl["verbal"][sid] = {s: {"t_b": seg["t_b"], "t_e": seg["t_e"], "events": []}
                               for s, seg in v.items()}
        tmpl["nonverbal"][sid] = {s: {"t_b": seg["t_b"], "t_e": seg["t_e"], "events": []}
                                  for s, seg in n.items()}
        nv = sum(len(seg["events"]) for seg in v.values())
        nn = sum(len(seg["events"]) for seg in n.values())
        print(f"[{sid}] segs={len(v)}  verbal_events={nv}  nonverbal_events={nn}")

    json.dump(ref, open(args.out_ref, "w", encoding="utf-8"), ensure_ascii=False)
    json.dump(tmpl, open(args.out_template, "w", encoding="utf-8"), ensure_ascii=False)
    print(f"[write] {args.out_ref}  &  {args.out_template}  ({len(sess_ids)} sessions)")


if __name__ == "__main__":
    main()
