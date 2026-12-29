"""Phrases to know a speaker's voice by: the "Послушать голос" item of a speaker's menu.

A random phrase may be one short word, or two people at once. So the phrases are chosen: a
few seconds where only this speaker talks, away from the others' words and read by the model
without much doubt, from different parts of the recording.
"""

PAUSE = 0.7      # a longer pause between words ends a phrase
LONGEST = 6.0    # seconds of a phrase that are played
ENOUGH = 4.0     # seconds after which a longer phrase is not better
APART = 1.0      # seconds to the nearest word of another speaker that are surely enough
WORD = 0.4       # seconds of speech one word counts for: a "word" of 5 s is mostly silence
MARGIN = 0.15    # played before and after the phrase, when no other word is there
PARTS = 6        # parts of the recording, one phrase from each


def phrases(segments, speaker):
    """[(start, end, text), ...] of the speaker, the best first; empty when they have no words."""
    words = sorted((word for segment in segments for word in segment.words), key=lambda word: word.start)
    runs = []   # [index of the first word, index after the last]
    for index, word in enumerate(words):
        if word.speaker != speaker:
            continue
        if runs and runs[-1][1] == index and word.start - words[index - 1].end < PAUSE \
                and word.end - words[runs[-1][0]].start <= LONGEST:
            runs[-1][1] = index + 1
        else:
            runs.append([index, index + 1])
    if not runs:
        return []
    found = []
    for first, after in runs:
        said = words[first:after]
        start, end = said[0].start, max(word.end for word in said)
        before = words[first - 1].end if first else start - APART
        behind = words[after].start if after < len(words) else end + APART
        # Only other speakers disturb; the same speaker going on does not.
        room = min(start - before if first and words[first - 1].speaker != speaker else APART,
                   behind - end if after < len(words) and words[after].speaker != speaker else APART, APART)
        sure = [word.confidence for word in said if word.confidence is not None]
        talk = min(end - start, WORD * len(said), ENOUGH)
        score = (talk / ENOUGH + 0.5 * max(room, 0.0) / APART
                 + 0.5 * (sum(sure) / len(sure) if sure else 0.8))
        found.append((score, max(0.0, start - min(MARGIN, max(0.0, start - before))),
                      min(end + min(MARGIN, max(0.0, behind - end)), start + LONGEST + MARGIN), " ".join(word.text for word in said)))
    begin, length = found[0][1], (found[-1][1] - found[0][1]) or 1.0
    best = {}
    for entry in found:
        part = min(PARTS - 1, int((entry[1] - begin) / length * PARTS))
        if part not in best or entry[0] > best[part][0]:
            best[part] = entry
    ranked = sorted(best.values(), key=lambda entry: -entry[0])
    # A part of the recording where they only said "yes" is left out when others have more.
    ranked = [entry for entry in ranked if entry[0] >= 0.7 * ranked[0][0]]
    return [entry[1:] for entry in ranked]
