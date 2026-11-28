"""v4 word confidence at the places the owner marked (plan 09 A3 question, B3).

The owner marked 160 places where v3 and v4 RNNT read differently (owner-marks-2026-11-28.json:
which model was right). The question left open: where v4 is wrong (v3 right, or neither),
is its confidence low, so the app underlines the word and the Whisper suggestion search
reads it? And where v4 is right, does it stay high (no false alarms)?

The confidences come from the app's own ONNX reading (parity_onnx.py output), whose words
equal upstream PyTorch's. A place's v4 words are those of review_page.py's places; the
lowest confidence among them decides whether the place gets an underline.

    python -I experiments/gigaam_v4/confidence_marks.py build/gigaam-v4-test build/v4-export/parity
"""

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import review_page  # noqa: E402  (places_in_piece, normal, LATIN: the same places as the page)

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from gigaam_app.config import Settings  # noqa: E402

FILES = ("lecture", "call2023", "interview", "audiozapis")


def place_confidence(place, onnx_words):
    """Lowest confidence among the ONNX words that make up the place's changed v4 words.

    Words are matched by normal form inside the place's time span (a little margin: the
    ONNX and PyTorch word times are the same frames, rounded differently). None when the
    place has no v4 words (v4 left words out) or none of them carries a confidence.
    """
    wanted = {review_page.normal(word) for word in place["new_changed"]}
    found = [w[3] for w in onnx_words
             if w[1] > place["start"] - 0.1 and w[0] < place["end"] + 0.1
             and review_page.normal(w[2]) in wanted and w[3] is not None]
    return min(found) if found else None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("test_folder", type=Path, help="build/gigaam-v4-test (v3/, v4/)")
    parser.add_argument("parity_folder", type=Path, help="parity_onnx.py outputs NAME-v4_rnnt-DEVICE.json")
    parser.add_argument("--device", default="gpu")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    marks = json.load(open(Path(__file__).with_name("owner-marks-2026-11-28.json"), encoding="utf-8"))
    settings = Settings()
    light, strong = settings.doubt_light, settings.doubt_strong

    rows = []
    for name in FILES:
        reading = args.parity_folder / f"{name}-v4_rnnt-{args.device}.json"
        if not reading.is_file():
            print(f"({name}: no ONNX reading yet, left out)")
            continue
        _, places, _, _ = review_page.compare_file(args.test_folder, name)
        onnx = json.load(open(reading, encoding="utf-8"))
        onnx_words = [w for piece in onnx["segments"] for w in piece["words"]]
        for place in places:
            key = f"{name}-{place['start']:.2f}"
            if key not in marks:
                continue
            confidence = place_confidence(place, onnx_words)
            latin_v3 = any(review_page.LATIN.search(w) for w in place["old_changed"])
            rows.append({"key": key, "mark": marks[key], "confidence": confidence,
                         "v3": " ".join(place["old_changed"]), "v4": " ".join(place["new_changed"]),
                         "v3_latin": latin_v3})

    def summary(selected):
        known = [r for r in selected if r["confidence"] is not None]
        wavy = sum(r["confidence"] < strong for r in known)
        dotted = sum(strong <= r["confidence"] < light for r in known)
        return (f"{len(selected)} places, {len(selected) - len(known)} without v4 words; "
                f"wavy (< {strong}) {wavy}, dotted (< {light}) {dotted}, "
                f"no underline {len(known) - wavy - dotted}")

    print(f"Underline thresholds from the app's defaults: doubt_strong {strong}, doubt_light {light}")
    for mark, title in (("v3", "v3 right (v4 wrong)"), ("none", "both wrong"),
                        ("v4", "v4 right"), ("both", "both right")):
        print(f"{title}: {summary([r for r in rows if r['mark'] == mark])}")
    latin = [r for r in rows if r["mark"] == "v3" and r["v3_latin"]]
    print(f"v3 right with Latin letters (English terms v4 spelt in Cyrillic): {summary(latin)}")
    for row in latin:
        shown = "-" if row["confidence"] is None else f"{row['confidence']:.3f}"
        print(f"  {row['key']}: v3 '{row['v3']}' / v4 '{row['v4']}' confidence {shown}")
    if args.out:
        args.out.write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
