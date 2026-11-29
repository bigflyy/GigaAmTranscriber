"""Doubt thresholds for v4 that underline as many words as v3's thresholds do (plan 09 C2).

The window underlines a word dotted below doubt_light (0.97) and wavy below doubt_strong
(0.80). At these thresholds v4 underlines 1.5-1.8x more words than v3 (B3). This finds the
v4 thresholds that give the same share of underlined words as v3 has at the defaults, over
the four Stage A files together (quantile matching), and shows per file what they give.
Then it checks the owner's 160 marked places (confidence_marks.py --out rows): how many of
the places where v4 is wrong stay underlined at the new thresholds.

Inputs are JSON only (no model runs): the app's v3 RNNT transcripts (TEST/v3/main/rnnt),
the app's v4 ONNX readings (PARITY/NAME-v4_rnnt-gpu.json, NAME-v4_ctc-gpu.json).

    python -I experiments/gigaam_v4/doubt_thresholds.py build/gigaam-v4-test build/v4-export/parity \
        --marks build/v4-export/confidence_rows.json
"""

import argparse
import json
from pathlib import Path
import sys

import numpy as np

FILES = ("lecture", "call2023", "interview", "audiozapis")
LIGHT, STRONG = 0.97, 0.80  # the app's defaults (config.Settings)


def confidences(path):
    """Word confidences of a transcript or reading (words are [start, end, text, confidence])."""
    data = json.load(open(path, encoding="utf-8"))
    return np.array([w[3] for s in data["segments"] for w in s["words"] if w[3] is not None])


def share_below(values, threshold):
    return float((values < threshold).mean())


def matched_threshold(values, target_share):
    """Largest threshold t (3 decimals, as the confidences are rounded) with share(values < t) <= target."""
    best = 0.0
    for t in np.round(np.arange(0.001, 1.0005, 0.001), 3):
        if share_below(values, t) <= target_share:
            best = float(t)
    return best


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("test_folder", type=Path)
    parser.add_argument("parity_folder", type=Path)
    parser.add_argument("--marks", type=Path, help="confidence_marks.py --out rows (v4 RNNT on the GPU)")
    parser.add_argument("--match", nargs="+", default=list(FILES),
                        help="files whose words set the target shares (default: all four)")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    v3 = {n: confidences(args.test_folder / "v3" / "main" / "rnnt" / f"{n}.json") for n in FILES}
    readings = {model: {n: confidences(args.parity_folder / f"{n}-{model}-gpu.json") for n in FILES}
                for model in ("v4_rnnt", "v4_ctc")}
    v3_all = np.concatenate([v3[n] for n in args.match])
    target_light, target_strong = share_below(v3_all, LIGHT), share_below(v3_all, STRONG)
    print(f"v3 RNNT, {', '.join(args.match)} ({len(v3_all)} words): underlined {target_light:.1%} "
          f"(< {LIGHT}), wavy {target_strong:.1%} (< {STRONG})")

    chosen = {}
    for model, files in readings.items():
        joined = np.concatenate([files[n] for n in args.match])
        light = matched_threshold(joined, target_light)
        strong = matched_threshold(joined, target_strong)
        chosen[model] = (light, strong)
        print(f"\n{model}: same shares as v3 at doubt_light {light}, doubt_strong {strong}")
        print(f"  {'file':11s} {'v3 at defaults':>18s} {model + ' at defaults':>22s} {model + ' at new':>18s}")
        for n in FILES:
            print(f"  {n:11s} {share_below(v3[n], LIGHT):7.1%} / {share_below(v3[n], STRONG):6.1%}   "
                  f"{share_below(files[n], LIGHT):10.1%} / {share_below(files[n], STRONG):6.1%}   "
                  f"{share_below(files[n], light):8.1%} / {share_below(files[n], strong):6.1%}")
        print("  (underlined / wavy share of words)")

    if args.marks:
        rows = json.load(open(args.marks, encoding="utf-8"))
        light, strong = chosen["v4_rnnt"]
        print(f"\nOwner's marked places, v4 RNNT confidence, defaults ({LIGHT}/{STRONG}) against new ({light}/{strong}):")
        for mark, title in (("v3", "v3 right (v4 wrong)"), ("none", "both wrong"),
                            ("v4", "v4 right"), ("both", "both right")):
            selected = [r for r in rows if r["mark"] == mark and r["confidence"] is not None]
            old = (sum(r["confidence"] < LIGHT for r in selected), sum(r["confidence"] < STRONG for r in selected))
            new = (sum(r["confidence"] < light for r in selected), sum(r["confidence"] < strong for r in selected))
            print(f"  {title:20s} {len(selected):3d} places with v4 words: underlined {old[0]:3d} -> {new[0]:3d}, "
                  f"wavy {old[1]:3d} -> {new[1]:3d}")
        latin = [r for r in rows if r["mark"] == "v3" and r["v3_latin"] and r["confidence"] is not None]
        kept = sum(r["confidence"] < light for r in latin)
        print(f"  English terms v4 spelt in Cyrillic: {kept} of {len(latin)} still underlined "
              f"({', '.join(f'{r['confidence']:.2f}' for r in latin)})")


if __name__ == "__main__":
    main()
