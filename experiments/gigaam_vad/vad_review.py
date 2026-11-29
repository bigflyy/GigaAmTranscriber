"""Compare the Silero and GigaAM VAD cuts and build a review page (plan 10 A3).

Reads OUT_DIR/NAME/CUT.json from cut_and_read.py. Pieces differ between cuts, so the words
are compared over the whole file: each cut's words in time order, matched by their normal
forms (lower case, no punctuation, e as for yo). Writes:
    OUT_DIR/summary.json - per file and cut: pieces, speech, words, times; per pair of cuts:
                           differing places, words one cut read where the other had no piece,
                           piece edges that cut through a word the other cut read whole.
    OUT.html             - counts, then the differing places with a short audio clip, both
                           texts, a strip showing both cuts' pieces, and buttons for marks
                           (kept in the browser, copied out as JSON).

The page holds pieces of the owner's own recordings: a local file, never published.

    python -I experiments/gigaam_vad/vad_review.py build/gigaam-vad-test build/gigaam-vad-test/review.html
"""

import argparse
import difflib
import html
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "gigaam_v4"))
from review_page import LATIN, clip, clock, is_filler, normal  # noqa: E402  (plan 09 page helpers)

FILES = ("lecture", "call2023", "interview", "audiozapis")
TITLES = {"lecture": "Лекция nlp-lab05 (19 мин)", "call2023": "Звонок 2023 (23 мин)",
          "interview": "Интервью (83 мин)", "audiozapis": "Аудиозапись (2 ч)"}
CUTS = ("silero25", "silero30", "gigaam30", "gigaam25")
LABELS = {"silero25": "Silero, 25 с (сейчас в приложении)", "silero30": "Silero, 30 с",
          "gigaam30": "GigaAM VAD, 30 с (как у авторов)", "gigaam25": "GigaAM VAD, 25 с"}
SHORT = {"silero25": "Silero 25", "silero30": "Silero 30", "gigaam30": "GigaAM 30", "gigaam25": "GigaAM 25"}
# Pairs compared: (a, b, places shown per file). The first is the main question.
PAIRS = (("silero25", "gigaam30", 30), ("silero25", "silero30", 8), ("gigaam30", "gigaam25", 8))
CONTEXT_WORDS = 4
GAP = 1.0         # changes closer than this (seconds) form one place
EDGE = 0.3        # a piece edge this close to a place makes it an "edge" place
STRIP_PAD = 6.0   # seconds of the piece strip on each side of a place


def load(folder, name):
    return {cut: json.load(open(folder / name / f"{cut}.json", encoding="utf-8")) for cut in CUTS}


def words_of(result):
    """All words of a cut in time order, [start, end, text], without punctuation-only tokens."""
    return [w[:3] for s in result["segments"] for w in s["words"] if normal(w[2])]


def pieces_of(result):
    return [(s["start"], s["end"]) for s in result["segments"]]


def inside(time, pieces):
    return any(start <= time <= end for start, end in pieces)


def lost_words(words, other_words, other_pieces):
    """Words of one cut outside every piece of the other cut that the other cut did not read
    either (no word of the same normal form within 1 s). Word times of a cut with long pieces
    often reach a little past the other cut's tight piece edges while both read the word."""
    lost = []
    for start, end, text in words:
        if inside((start + end) / 2, other_pieces):
            continue
        key = normal(text)
        if not any(normal(o[2]) == key and abs(o[0] - start) < 1.0 for o in other_words):
            lost.append([round(start, 2), text])
    return lost


def covered_seconds(a, b):
    """Seconds inside pieces of a and not inside pieces of b (pieces of one cut never overlap)."""
    total = 0.0
    for start, end in a:
        length = end - start
        for other_start, other_end in b:
            overlap = min(end, other_end) - max(start, other_start)
            if overlap > 0:
                length -= overlap
        total += max(0.0, length)
    return total


def inner_edges(pieces):
    """Edges where one piece ends and the next starts at once: a cut inside running speech."""
    return [end for (_, end), (start, _) in zip(pieces, pieces[1:]) if start - end < 0.05]


def split_words(edges, own_pieces, other_words, other_pieces):
    """Edges of one cut that fall inside a word the other cut read whole (not at its own edge)."""
    other_edges = [e for p in other_pieces for e in p]
    found = []
    for edge in edges:
        if any(abs(edge - e) < 0.2 for e in other_edges):
            continue
        for start, end, text in other_words:
            if start < edge - 0.03 and end > edge + 0.03:
                found.append((edge, text))
                break
    return found


def places(a_words, b_words, a_pieces, b_pieces):
    """Differing places between two cuts' word streams (filler-only places dropped)."""
    matcher = difflib.SequenceMatcher(a=[normal(w[2]) for w in a_words], b=[normal(w[2]) for w in b_words],
                                      autojunk=False)
    groups = []
    for tag, a0, a1, b0, b1 in matcher.get_opcodes():
        if tag == "equal":
            continue
        spans = a_words[a0:a1] + b_words[b0:b1]
        start, end = min(w[0] for w in spans), max(w[1] for w in spans)
        if groups and start - groups[-1]["end"] < GAP:
            group = groups[-1]
            group.update(a1=a1, b1=b1, end=max(end, group["end"]))
        else:
            group = {"a0": a0, "a1": a1, "b0": b0, "b1": b1, "start": start, "end": end, "a_set": set(), "b_set": set()}
            groups.append(group)
        group["a_set"].update(range(a0, a1))
        group["b_set"].update(range(b0, b1))
    edges = [e for p in a_pieces + b_pieces for e in p]
    found = []
    for g in groups:
        a_changed = [a_words[i][2] for i in sorted(g["a_set"])]
        b_changed = [b_words[i][2] for i in sorted(g["b_set"])]
        if all(is_filler(w) for w in a_changed + b_changed):
            continue
        middle = (g["start"] + g["end"]) / 2
        if not b_changed and not inside(middle, b_pieces):
            kind = "only_a"   # b had no piece here: b skipped this speech
        elif not a_changed and not inside(middle, a_pieces):
            kind = "only_b"
        elif any(g["start"] - EDGE <= e <= g["end"] + EDGE for e in edges):
            kind = "edge"     # a piece edge of either cut is at the place
        else:
            kind = "context"  # both read it inside a piece; the surrounding audio differs
        a_lo, a_hi = max(0, g["a0"] - CONTEXT_WORDS), min(len(a_words), g["a1"] + CONTEXT_WORDS)
        b_lo, b_hi = max(0, g["b0"] - CONTEXT_WORDS), min(len(b_words), g["b1"] + CONTEXT_WORDS)
        found.append({"start": g["start"], "end": g["end"], "kind": kind,
                      "changed": max(len(a_changed), len(b_changed)),
                      "a": [(a_words[i][2], i in g["a_set"]) for i in range(a_lo, a_hi)],
                      "b": [(b_words[i][2], i in g["b_set"]) for i in range(b_lo, b_hi)],
                      "a_changed": a_changed, "b_changed": b_changed})
    return found


def compare(folder):
    summary = {"files": {}, "pairs": {}}
    all_places = {}
    for name in FILES:
        results = load(folder, name)
        summary["files"][name] = {cut: {k: r[k] for k in ("audio_seconds", "pieces", "longest_piece", "piece_seconds",
                                                           "speech_seconds", "words", "vad_seconds", "vad_threads",
                                                           "read_seconds", "provider")}
                                  for cut, r in results.items()}
        for cut, r in results.items():
            summary["files"][name][cut]["latin_words"] = sum(1 for w in words_of(r) if LATIN.search(w[2]))
        for a, b, _ in PAIRS:
            ra, rb = results[a], results[b]
            aw, bw, ap, bp = words_of(ra), words_of(rb), pieces_of(ra), pieces_of(rb)
            found = places(aw, bw, ap, bp)
            all_places[(name, a, b)] = (ra["audio"], found, ap, bp)
            summary["pairs"].setdefault(f"{a}-{b}", {})[name] = {
                "places": len(found), "changed_words": sum(p["changed"] for p in found),
                "kinds": {k: sum(p["kind"] == k for p in found) for k in ("only_a", "only_b", "edge", "context")},
                "a_words_lost_by_b": lost_words(aw, bw, bp),
                "b_words_lost_by_a": lost_words(bw, aw, ap),
                "a_seconds_outside_b": round(covered_seconds(ap, bp), 1),
                "b_seconds_outside_a": round(covered_seconds(bp, ap), 1),
                "a_edges_in_running_speech": len(inner_edges(ap)),
                "b_edges_in_running_speech": len(inner_edges(bp)),
                "a_edges_through_b_word": [[round(t, 2), w] for t, w in split_words(inner_edges(ap), ap, bw, bp)],
                "b_edges_through_a_word": [[round(t, 2), w] for t, w in split_words(inner_edges(bp), bp, aw, ap)],
            }
    return summary, all_places


def pick(found, most):
    """Places shown: lost speech first, then the most changed words; in time order."""
    order = {"only_a": 0, "only_b": 0, "edge": 1, "context": 1}
    shown = sorted(found, key=lambda p: (order[p["kind"]], -p["changed"]))[:most]
    return sorted(shown, key=lambda p: p["start"])


def line(words, css):
    parts = [f'<mark class="{css}">{html.escape(text)}</mark>' if changed else html.escape(text)
             for text, changed in words]
    if not any(changed for _, changed in words):
        parts.append(f'<mark class="{css} gap">(нет слов)</mark>')
    return " ".join(parts)


def strip(place, a_pieces, b_pieces, a, b):
    """SVG: both cuts' pieces around the place, the place shaded, edges as gaps."""
    lo, hi = place["start"] - STRIP_PAD, place["end"] + STRIP_PAD
    width = 600

    def x(t):
        return (min(max(t, lo), hi) - lo) / (hi - lo) * width

    rows = []
    for row, (pieces, css, cut) in enumerate(((a_pieces, "pa", a), (b_pieces, "pb", b))):
        y = 4 + row * 16
        rows.append(f'<text x="{width + 6}" y="{y + 10}" class="sl">{SHORT[cut]}</text>')
        for start, end in pieces:
            if end < lo or start > hi:
                continue
            rows.append(f'<rect x="{x(start) + 0.5:.1f}" y="{y}" width="{max(1.0, x(end) - x(start) - 1):.1f}" '
                        f'height="12" rx="2" class="{css}"/>')
    shade = f'<rect x="{x(place["start"]):.1f}" y="0" width="{max(2.0, x(place["end"]) - x(place["start"])):.1f}" ' \
            f'height="38" class="here"/>'
    return (f'<svg class="strip" viewBox="0 0 {width + 80} 38" role="img" '
            f'aria-label="Куски обеих нарезок вокруг места">{shade}{"".join(rows)}</svg>')


KIND_TEXT = {"only_a": "{b} пропустил этот кусок речи", "only_b": "{a} пропустил этот кусок речи",
             "edge": "рядом граница куска", "context": "внутри куска, разный окружающий звук"}


def render(summary, all_places):
    file_rows = []
    for name in FILES:
        for index, cut in enumerate(CUTS):
            s = summary["files"][name][cut]
            title = f'<td rowspan="4">{TITLES[name]}</td>' if index == 0 else ""
            file_rows.append(
                f"<tr>{title}<td>{LABELS[cut]}</td><td>{s['pieces']}</td><td>{s['longest_piece']:.1f}</td>"
                f"<td>{s['piece_seconds'] / 60:.1f}</td><td>{s['speech_seconds'] / 60:.1f}</td><td>{s['words']}</td><td>{s['latin_words']}</td>"
                f"<td>{s['vad_seconds']:.1f}</td><td>{s['read_seconds']:.1f}</td></tr>")
    pair_rows, sections = [], []
    for a, b, most in PAIRS:
        for name in FILES:
            p = summary["pairs"][f"{a}-{b}"][name]
            pair_rows.append(
                f"<tr><td>{SHORT[a]} / {SHORT[b]}</td><td>{TITLES[name]}</td><td>{p['places']}</td>"
                f"<td>{p['changed_words']}</td><td>{len(p['a_words_lost_by_b'])} / {len(p['b_words_lost_by_a'])}</td>"
                f"<td>{len(p['a_edges_through_b_word'])} / {len(p['b_edges_through_a_word'])}</td></tr>")
        blocks = []
        for name in FILES:
            audio, found, ap, bp = all_places[(name, a, b)]
            rows = []
            for place in pick(found, most):
                key = f"{a}-{b}-{name}-{place['start']:.2f}"
                why = KIND_TEXT[place["kind"]].format(a=SHORT[a], b=SHORT[b])
                rows.append(f"""
<div class="place" data-key="{key}">
  <div class="when">{clock(place['start'])}</div>
  <audio controls preload="none" src="{clip(audio, place['start'], place['end'])}"></audio>
  <div class="texts">
    <div class="why">{why}</div>
    <div><span class="tag">{SHORT[a]}</span> {line(place['a'], 'ma')}</div>
    <div><span class="tag">{SHORT[b]}</span> {line(place['b'], 'mb')}</div>
    {strip(place, ap, bp, a, b)}
  </div>
  <div class="vote">
    <button data-v="a">прав {SHORT[a]}</button><button data-v="b">прав {SHORT[b]}</button>
    <button data-v="both">оба верно</button><button data-v="none">оба неверно</button>
  </div>
</div>""")
            blocks.append(f"<h3>{TITLES[name]}</h3><p class='note'>Показано {min(len(found), most)} из {len(found)} "
                          f"мест: сначала пропущенная речь, потом места с большим числом слов.</p>" + "".join(rows))
        sections.append(f'<h2>{LABELS[a]} против: {LABELS[b]}</h2>' + "".join(blocks))
    return (PAGE.replace("{FILES}", "".join(file_rows)).replace("{PAIRS}", "".join(pair_rows))
            .replace("{SECTIONS}", "".join(sections)))


PAGE = """<!doctype html>
<html lang="ru"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Silero VAD и GigaAM VAD: как нарезка меняет текст</title>
<style>
:root { color-scheme: light dark; --bg:#fbfaf8; --fg:#1d1d1f; --muted:#6b6b70; --line:#e3e1dc;
        --a:#d8e3f7; --b:#f5dfc4; --pa:#4f7fd6; --pb:#d08a2e; --here:#00000012; --pick:#2f6fdb; }
@media (prefers-color-scheme: dark) { :root { --bg:#17181a; --fg:#ececec; --muted:#9a9aa0; --line:#2c2d30;
        --a:#24385c; --b:#5a4020; --pa:#6b9cff; --pb:#e0a050; --here:#ffffff18; --pick:#6b9cff; } }
body { background:var(--bg); color:var(--fg); font:16px/1.5 system-ui, "Segoe UI", sans-serif;
       max-width:1040px; margin:2rem auto; padding:0 1rem; }
h1 { font-size:1.5rem; margin-bottom:.2rem } h2 { margin-top:3rem; border-bottom:1px solid var(--line) }
.note { color:var(--muted); font-size:.92rem }
table { border-collapse:collapse; width:100%; font-size:.9rem; font-variant-numeric:tabular-nums; margin:.8rem 0 }
td, th { padding:.3rem .5rem; border-bottom:1px solid var(--line); text-align:right; vertical-align:top }
td:first-child, th:first-child, td:nth-child(2), th:nth-child(2) { text-align:left }
.place { display:grid; grid-template-columns:4.5rem 1fr; gap:.3rem 1rem; padding:.9rem 0; border-bottom:1px solid var(--line) }
.when { color:var(--muted); font-variant-numeric:tabular-nums; padding-top:.3rem }
audio { height:2rem; width:100% } .texts, .vote { grid-column:2 }
.why { color:var(--muted); font-size:.85rem }
.tag { display:inline-block; min-width:5.2rem; color:var(--muted); font-size:.8rem }
mark { border-radius:3px; padding:0 .15rem; color:inherit } mark.ma { background:var(--a) } mark.mb { background:var(--b) }
mark.gap { font-style:italic; font-size:.85rem }
.strip { width:100%; max-width:680px; height:38px; margin-top:.3rem; display:block }
.strip .pa { fill:var(--pa) } .strip .pb { fill:var(--pb) } .strip .here { fill:var(--here) }
.strip .sl { fill:var(--muted); font-size:10px; font-family:system-ui, sans-serif }
.vote button { font:inherit; font-size:.85rem; margin:.3rem .4rem 0 0; padding:.2rem .7rem; border-radius:999px;
               border:1px solid var(--line); background:transparent; color:inherit; cursor:pointer }
.vote button.on { background:var(--pick); border-color:var(--pick); color:#fff }
#tally { position:sticky; top:0; background:var(--bg); padding:.5rem 0; border-bottom:1px solid var(--line); z-index:1 }
#copy { font:inherit; font-size:.85rem; margin-left:1rem }
</style></head><body>
<h1>Silero VAD и GigaAM VAD: как нарезка меняет текст</h1>
<p class="note">Каждая запись нарезана на куски четырьмя способами, каждый кусок прочитан одной и той же моделью
(GigaAM v4 RNNT, как в приложении, на видеокарте). Поэтому разница в тексте идёт только от нарезки: какие места
найдены как речь, где проходят границы кусков и сколько звука вокруг слова попало в кусок. Различия только в
пунктуации, заглавных буквах и звуках вроде "э-э" не считаются. Полоска под текстом показывает куски обеих
нарезок вокруг места (серым - само место). Ваши отметки хранятся в этом браузере; кнопка вверху копирует их.</p>
<table><tr><th>Файл</th><th>Нарезка</th><th>Кусков</th><th>Самый длинный, с</th><th>В кусках, мин</th>
<th>Речь, мин</th><th>Слов</th><th>Из них латиницей</th><th>Поиск речи, с (CPU)</th><th>Чтение, с</th></tr>{FILES}</table>
<p class="note">"В кусках" - всё, что отдано модели (с паузами внутри кусков). "Речь" - что сам VAD счёл речью,
до склейки и отступов. Поиск речи: Silero в 1 поток, как в приложении; GigaAM VAD в 4 потока. Время мерилось, пока компьютер
был занят другими задачами: годится только для порядка (одни и те же куски звонка читались то 18, то 35 с).</p>
<table><tr><th>Пара</th><th>Файл</th><th>Мест с разницей</th><th>Изменённых слов</th>
<th>Слов, которые другая потеряла</th><th>Границ посреди слова другой</th></tr>{PAIRS}</table>
<p class="note">"Слов, которые другая потеряла": слова первой (второй) нарезки там, где у другой нарезки
куска не было и где другая не написала то же слово рядом (в пределах 1 с), то есть речь, которую другая пропустила. "Границ посреди слова": граница
между соседними кусками первой (второй) нарезки там, где другая прочитала одно целое слово.</p>
<div id="tally"></div>
{SECTIONS}
<script>
const store = "gigaam-vad-review";
const marks = JSON.parse(localStorage.getItem(store) || "{}");
function show() {
  const count = {};
  document.querySelectorAll(".place").forEach(p => {
    const v = marks[p.dataset.key];
    p.querySelectorAll("button").forEach(b => b.classList.toggle("on", b.dataset.v === v));
    if (v) { const pair = p.dataset.key.split("-").slice(0, 2).join(" / "); count[pair] = count[pair] || {a:0,b:0,both:0,none:0}; count[pair][v]++; }
  });
  const parts = Object.entries(count).map(([pair, c]) => `${pair}: первая ${c.a}, вторая ${c.b}, оба ${c.both}, никто ${c.none}`);
  document.getElementById("tally").innerHTML = "Отмечено: " + (parts.join("; ") || "пока ничего") +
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
    summary, all_places = compare(args.folder)
    with open(args.folder / "summary.json", "w", encoding="utf-8") as handle:
        json.dump(summary, handle, ensure_ascii=False, indent=1)
    for pair, files in summary["pairs"].items():
        for name, p in files.items():
            print(f"{pair} {name}: {p['places']} places ({p['kinds']}), {p['changed_words']} words, "
                  f"lost {len(p['a_words_lost_by_b'])}/{len(p['b_words_lost_by_a'])} words, "
                  f"edges through words {len(p['a_edges_through_b_word'])}/{len(p['b_edges_through_a_word'])}")
    args.out.write_text(render(summary, all_places), encoding="utf-8")
    print(f"-> {args.out} ({args.out.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
