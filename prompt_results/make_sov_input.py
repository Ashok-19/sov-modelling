#!/usr/bin/env python3
"""
Turn the Gemini classification output (results_v1.json / results_v2.json from the
MS prompt test) into the input this pipeline expects.

  python prompt_results/make_sov_input.py prompt_results/results_v1.json
  -> prompt_results/sov_input_v1.json

The output JSON is a list of posts with only the three fields the pipeline reads:
  {"Post_ID": "...", "Message": "<post text>", "topics": "9. Diagnosis & Healthcare Navigation"}

Left out:
  - posts the prompt marked "Not MS-related" (blank topic, only a reason)
  - posts Gemini never answered (no topic)
Topic numbers follow the order of the topics in the classification prompt.
"""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

# Same order as the PRIMARY TOPIC list in the classification prompt.
TOPIC_NUMBERS = {
    "Efficacy & Clinical Outcomes": 1,
    "Safety, Side Effects & Tolerability": 2,
    "Administration & Treatment Experience": 3,
    "Switching & Competitor Comparison": 4,
    "Unmet Needs & Care Gaps": 5,
    "Alternative, Holistic & Lifestyle Care": 6,
    "Access, Cost & Coverage": 7,
    "Mechanism, R&D & Approvals": 8,
    "Diagnosis & Healthcare Navigation": 9,
    "Awareness & Community": 10,
    "Misconceptions": 11,
}
NON_MS_PREFIX = "Not MS-related"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("results", help="results_v1.json (or results_v2.json) from the prompt test")
    ap.add_argument("-o", "--out", help="output file (default: sov_input_<v1|v2>.json next to the input)")
    args = ap.parse_args()

    src = Path(args.results)
    rows = json.loads(src.read_text(encoding="utf-8"))

    out, non_ms, unanswered, empty_text = [], [], [], []
    unknown = Counter()
    for r in rows:
        topic = (r.get("primary_topic") or "").strip()
        reason = str(r.get("reason") or "").strip()
        if not topic:
            (non_ms if reason.startswith(NON_MS_PREFIX) else unanswered).append(str(r.get("id")))
            continue
        if topic not in TOPIC_NUMBERS:
            unknown[topic] += 1
            continue
        text = str(r.get("text") or "").strip()
        if not text:
            empty_text.append(str(r.get("id")))
            continue
        out.append({"Post_ID": str(r["id"]),
                    "Message": text,
                    "topics": f"{TOPIC_NUMBERS[topic]}. {topic}"})

    if unknown:
        sys.exit(f"Topic names not in the prompt's list (fix or map them first): {dict(unknown)}")

    version = src.stem.replace("results_", "")
    dest = Path(args.out) if args.out else src.with_name(f"sov_input_{version}.json")
    dest.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"Read {len(rows)} posts from {src.name}")
    print(f"  removed {len(non_ms)} not MS-related")
    print(f"  removed {len(unanswered)} with no answer from the model")
    if empty_text:
        print(f"  removed {len(empty_text)} with empty text")
    print(f"Wrote {len(out)} posts to {dest}")
    for name, n in sorted(TOPIC_NUMBERS.items(), key=lambda x: x[1]):
        print(f"  {n:>2}. {name:42s} {sum(1 for o in out if o['topics'] == f'{n}. {name}')}")


if __name__ == "__main__":
    main()
