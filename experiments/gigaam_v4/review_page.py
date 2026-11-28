"""Review page: where GigaAM v3 and v4 write different words (plan 09 A3).

Reads, per file, the app's v3 RNNT transcript (experiments/cpu_asr/main_text.py) and the v4
readings of the same pieces (read_v4.py), finds the places where the words differ, and writes
one self-contained HTML page: counts per file, then the differing places, each with a short
audio clip (inline MP3) and buttons to mark which model is right. The marks stay in the
browser (localStorage) and can be copied out as JSON.

The page holds pieces of the owner's own recordings, so it stays a local file (not published).

    python -I experiments/gigaam_v4/review_page.py build/gigaam-v4-test OUT.html
"""

import argparse
import base64
import difflib
import html
import json
import re
import subprocess
import sys
from pathlib import Path

FILES = ("lecture", "call2023", "interview", "audiozapis")
TITLES = {"lecture": "Лекция nlp-lab05 (19 мин)", "call2023": "Звонок 2023 (23 мин)",
          "interview": "Интервью (83 мин)", "audiozapis": "Аудиозапись (2 ч)"}
MOST_PLACES = 40          # places shown per file (all are counted)
CONTEXT_WORDS = 3         # unchanged words shown on each side of a place
CLIP_PAD = 0.8            # seconds of audio before and after a place
LATIN = re.compile(r"[A-Za-z]")


def normal(word):
    """A word for comparison: lower case, ё as е, no punctuation around it."""
    return re.sub(r"[^\w-]+", "", word.lower().replace("ё", "е")).strip("-")


FILLER = re.compile(r"(э+|а+|м+|и+|о+|у+|хм+|эм+)(-(э+|а+|м+|и+|о+|у+))+|хм+|эм+|мм+|э+м*")


def is_filler(word):
    """A hesitation sound such as "э-э-э", "а-а", "м-м", "хмм" (a lone "а", "и", "о" is a word)."""
    return bool(FILLER.fullmatch(normal(word)))


def latin_words(words):
    return sum(1 for word in words if LATIN.search(word))


def timed_words(words):
    """[(start, end, text)] from v3 ([s, e, text, conf]) or v4 ([s, e, text]) word lists."""
    return [(word[0], word[1], word[2]) for word in words]


def words_between(words, start, end):
    """Text of the timed words that overlap [start, end]."""
    return " ".join(text for word_start, word_end, text in words if word_end > start and word_start < end)


def places_in_piece(old_words, new_words, ctc_words, gap=1.0):
    """Differing places of one piece: v3 words against v4 RNNT words, by their normal forms.

    Words without a normal form (a lone dash) are left out. Changes less than `gap` seconds
    apart form one place, so a clip is not cut twice. A place keeps the word ranges on both
    sides with a few unchanged neighbours, and which of its words changed.
    """
    old = [w for w in old_words if normal(w[2])]
    new = [w for w in new_words if normal(w[2])]
    matcher = difflib.SequenceMatcher(a=[normal(w[2]) for w in old], b=[normal(w[2]) for w in new],
                                      autojunk=False)
    groups = []
    for tag, a0, a1, b0, b1 in matcher.get_opcodes():
        if tag == "equal":
            continue
        spans = old[a0:a1] + new[b0:b1]
        start, end = min(w[0] for w in spans), max(w[1] for w in spans)
        if groups and start - groups[-1]["end"] < gap:
            group = groups[-1]
            group.update(a1=a1, b1=b1, end=max(end, group["end"]))
        else:
            group = {"a0": a0, "a1": a1, "b0": b0, "b1": b1, "start": start, "end": end,
                     "old_set": set(), "new_set": set()}
            groups.append(group)
        group["old_set"].update(range(a0, a1))
        group["new_set"].update(range(b0, b1))
    places = []
    for group in groups:
        changed_words = [old[i][2] for i in group["old_set"]] + [new[i][2] for i in group["new_set"]]
        filler_only = all(is_filler(word) for word in changed_words)
        a_lo, a_hi = max(0, group["a0"] - CONTEXT_WORDS), min(len(old), group["a1"] + CONTEXT_WORDS)
        b_lo, b_hi = max(0, group["b0"] - CONTEXT_WORDS), min(len(new), group["b1"] + CONTEXT_WORDS)
        places.append({
            "start": group["start"], "end": group["end"],
            "changed": max(len(group["old_set"]), len(group["new_set"])),
            "old": [(old[i][2], i in group["old_set"]) for i in range(a_lo, a_hi)],
            "new": [(new[i][2], i in group["new_set"]) for i in range(b_lo, b_hi)],
            "old_changed": [old[i][2] for i in sorted(group["old_set"])],
            "new_changed": [new[i][2] for i in sorted(group["new_set"])],
            "ctc": words_between(ctc_words, group["start"] - 0.05, group["end"] + 0.05),
            "filler_only": filler_only,
        })
    return places


def compare_file(folder, name):
    v3 = json.load(open(folder / "v3" / "main" / "rnnt" / f"{name}.json", encoding="utf-8"))
    rnnt = json.load(open(folder / "v4" / f"{name}-v4_rnnt.json", encoding="utf-8"))
    ctc = json.load(open(folder / "v4" / f"{name}-v4_ctc.json", encoding="utf-8"))
    places, counts = [], {"v3_words": 0, "v4_words": 0, "ctc_words": 0, "changed": 0,
                          "v3_latin": 0, "v4_latin": 0, "ctc_latin": 0, "punct_only": 0,
                          "v3_fillers": 0, "v4_fillers": 0, "filler_places": 0}
    for old_piece, new_piece, ctc_piece in zip(v3["segments"], rnnt["segments"], ctc["segments"]):
        assert abs(old_piece["start"] - new_piece["start"]) < 0.01, "pieces do not line up"
        old_words = timed_words(old_piece["words"])
        new_words = timed_words(new_piece["heads"]["e2e"]["words"])
        ctc_words = timed_words(ctc_piece["heads"]["e2e"]["words"])
        counts["v3_words"] += len(old_words)
        counts["v4_words"] += len(new_words)
        counts["ctc_words"] += len(ctc_words)
        counts["v3_latin"] += latin_words(w[2] for w in old_words)
        counts["v4_latin"] += latin_words(w[2] for w in new_words)
        counts["ctc_latin"] += latin_words(w[2] for w in ctc_words)
        counts["v3_fillers"] += sum(is_filler(w[2]) for w in old_words)
        counts["v4_fillers"] += sum(is_filler(w[2]) for w in new_words)
        piece_places = places_in_piece(old_words, new_words, ctc_words)
        counts["filler_places"] += sum(place["filler_only"] for place in piece_places)
        piece_places = [place for place in piece_places if not place["filler_only"]]
        counts["changed"] += sum(place["changed"] for place in piece_places)
        if not piece_places and old_piece["text"] != new_piece["heads"]["e2e"]["text"]:
            counts["punct_only"] += 1
        places.extend(piece_places)
    timing = {"v3": (v3["seconds"], v3["device"]), "v4_rnnt": (rnnt["seconds"], "CPU, PyTorch"),
              "v4_ctc": (ctc["seconds"], "CPU, PyTorch"), "audio": rnnt["audio_seconds"]}
    return v3["audio"], places, counts, timing


def pick(places):
    """Places to show: those with Latin letters on either side first, then the longest."""
    def weight(place):
        latin = any(LATIN.search(w) for w in place["old_changed"] + place["new_changed"])
        return (not latin, -place["changed"])
    shown = sorted(places, key=weight)[:MOST_PLACES]
    return sorted(shown, key=lambda place: place["start"])


def clip(audio, start, end):
    """The place's audio, padded, as an inline MP3 data address (mono, 48 kbit/s)."""
    begin = max(0.0, start - CLIP_PAD)
    command = ["ffmpeg", "-nostdin", "-v", "error", "-ss", f"{begin:.2f}", "-t", f"{end - begin + CLIP_PAD:.2f}",
               "-i", audio, "-ac", "1", "-ar", "22050", "-b:a", "48k", "-f", "mp3", "-"]
    data = subprocess.run(command, check=True, capture_output=True).stdout
    return "data:audio/mpeg;base64," + base64.b64encode(data).decode()


def line(words, css):
    """Words of one side, the changed ones highlighted; "(нет)" when this side has none changed."""
    parts = [f'<mark class="{css}">{html.escape(text)}</mark>' if changed else html.escape(text)
             for text, changed in words]
    if not any(changed for _, changed in words):
        parts.append(f'<mark class="{css} gap">(нет слов)</mark>')
    return " ".join(parts)


def clock(seconds):
    seconds = int(seconds)
    return f"{seconds // 3600}:{seconds % 3600 // 60:02d}:{seconds % 60:02d}" if seconds >= 3600 \
        else f"{seconds // 60}:{seconds % 60:02d}"


def render(folder):
    sections, summary_rows = [], []
    for name in FILES:
        audio, places, counts, timing = compare_file(folder, name)
        share = 100 * counts["changed"] / max(1, counts["v3_words"])
        summary_rows.append(
            f"<tr><td>{TITLES[name]}</td><td>{counts['v3_words']}</td><td>{counts['v4_words']}</td>"
            f"<td>{len(places)}</td><td>{share:.1f}%</td>"
            f"<td>{counts['v3_latin']} / {counts['v4_latin']} / {counts['ctc_latin']}</td>"
            f"<td>{counts['v3_fillers']} / {counts['v4_fillers']}</td>"
            f"<td>{timing['v4_rnnt'][0]:.0f} с / {timing['v4_ctc'][0]:.0f} с</td></tr>")
        rows = []
        for index, place in enumerate(pick(places)):
            key = f"{name}-{place['start']:.2f}"
            rows.append(f"""
<div class="place" data-key="{key}">
  <div class="when">{clock(place['start'])}</div>
  <audio controls preload="none" src="{clip(audio, place['start'], place['end'])}"></audio>
  <div class="texts">
    <div><span class="tag">v3</span> {line(place['old'], 'old')}</div>
    <div><span class="tag">v4</span> {line(place['new'], 'new')}</div>
    <div class="ctc"><span class="tag">v4 CTC</span> {html.escape(place['ctc']) or '(нет)'}</div>
  </div>
  <div class="vote">
    <button data-v="v3">прав v3</button><button data-v="v4">прав v4</button>
    <button data-v="both">оба верно</button><button data-v="none">оба неверно</button>
  </div>
</div>""")
        sections.append(f"<h2>{TITLES[name]}</h2><p class='note'>Показано {min(len(places), MOST_PLACES)} "
                        f"из {len(places)} мест: сначала с английскими словами, потом самые длинные.</p>"
                        + "".join(rows))
    return PAGE.replace("{SUMMARY}", "".join(summary_rows)).replace("{SECTIONS}", "".join(sections))


PAGE = """<!doctype html>
<html lang="ru"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>GigaAM v3 и v4: где они пишут по-разному</title>
<style>
:root { color-scheme: light dark; --bg:#fbfaf8; --fg:#1d1d1f; --muted:#6b6b70; --line:#e3e1dc;
        --old:#f6d5d0; --new:#cfe8d6; --pick:#2f6fdb; }
@media (prefers-color-scheme: dark) { :root { --bg:#17181a; --fg:#ececec; --muted:#9a9aa0; --line:#2c2d30;
        --old:#5a2d28; --new:#264a33; --pick:#6b9cff; } }
body { background:var(--bg); color:var(--fg); font:16px/1.5 system-ui, "Segoe UI", sans-serif;
       max-width:1000px; margin:2rem auto; padding:0 1rem; }
h1 { font-size:1.5rem; margin-bottom:.2rem } h2 { margin-top:2.5rem; border-bottom:1px solid var(--line) }
.note { color:var(--muted); font-size:.92rem }
table { border-collapse:collapse; width:100%; font-size:.92rem; font-variant-numeric:tabular-nums }
td, th { padding:.35rem .5rem; border-bottom:1px solid var(--line); text-align:right }
td:first-child, th:first-child { text-align:left }
.place { display:grid; grid-template-columns:4.5rem 1fr; gap:.3rem 1rem; padding:.9rem 0;
         border-bottom:1px solid var(--line) }
.when { color:var(--muted); font-variant-numeric:tabular-nums; padding-top:.3rem }
audio { height:2rem; width:100% } .texts, .vote { grid-column:2 }
.tag { display:inline-block; min-width:3.6rem; color:var(--muted); font-size:.8rem }
mark { border-radius:3px; padding:0 .15rem; color:inherit } mark.old { background:var(--old) }
mark.new { background:var(--new) } mark.gap { font-style:italic; font-size:.85rem }
.ctc { color:var(--muted); font-size:.92rem }
.vote button { font:inherit; font-size:.85rem; margin:.3rem .4rem 0 0; padding:.2rem .7rem; border-radius:999px;
               border:1px solid var(--line); background:transparent; color:inherit; cursor:pointer }
.vote button.on { background:var(--pick); border-color:var(--pick); color:#fff }
#tally { position:sticky; top:0; background:var(--bg); padding:.5rem 0; border-bottom:1px solid var(--line); z-index:1 }
#copy { font:inherit; font-size:.85rem; margin-left:1rem }
</style></head><body>
<h1>GigaAM v3 и v4: где они пишут по-разному</h1>
<p class="note">Обе модели читают одни и те же куски речи (их нашёл Silero в приложении), так что разница идёт
только от модели. v3 = RNNT в приложении сейчас; v4 = upstream PyTorch на процессоре (ещё не ONNX), голова e2e
(с пунктуацией). Различия только в пунктуации и заглавных буквах не считаются. Места, где разница только в звуках
вроде "э-э-э", "а-а", "м-м" (v3 их пишет, v4 почти всегда пропускает), не показаны и не входят в "Мест с
разницей": их число в отдельной колонке. Ваши отметки хранятся в этом
браузере.</p>
<table><tr><th>Файл</th><th>Слов v3</th><th>Слов v4</th><th>Мест с разницей</th><th>Изменённых слов</th>
<th>Латиницей v3 / v4 / v4 CTC</th><th>"Э-э", "м-м" v3 / v4</th><th>Время v4 RNNT / CTC (CPU)</th></tr>{SUMMARY}</table>
<div id="tally"></div>
{SECTIONS}
<script>
const store = "gigaam-v4-review";
const marks = JSON.parse(localStorage.getItem(store) || "{}");
function show() {
  const count = {v3:0, v4:0, both:0, none:0};
  document.querySelectorAll(".place").forEach(p => {
    const v = marks[p.dataset.key];
    p.querySelectorAll("button").forEach(b => b.classList.toggle("on", b.dataset.v === v));
    if (v) count[v]++;
  });
  document.getElementById("tally").innerHTML =
    `Отмечено: прав v3 <b>${count.v3}</b>, прав v4 <b>${count.v4}</b>, оба верно ${count.both}, оба неверно ${count.none}` +
    `<button id="copy">Скопировать отметки</button>`;
  document.getElementById("copy").onclick = () => navigator.clipboard.writeText(JSON.stringify(marks));
}
document.addEventListener("click", e => {
  const b = e.target.closest(".vote button"); if (!b) return;
  const key = b.closest(".place").dataset.key;
  marks[key] = marks[key] === b.dataset.v ? undefined : b.dataset.v;
  localStorage.setItem(store, JSON.stringify(marks)); show();
});
show();
</script></body></html>"""


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    args.out.write_text(render(args.folder), encoding="utf-8")
    print(f"-> {args.out} ({args.out.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
