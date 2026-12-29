"""Undo and redo of the changes made to a transcript in the window.

A change is found by comparing the transcript before and after it, so everything that
changed is known, whichever function did it: the words of a line, a word's speaker, the
offers kept on a word (plan 06), the speakers' names. Taking a change back puts exactly
those things back.

Changes are taken back last first, so the text is then as the change left it, with one
exception: the search for offers runs in the background and may have added some since.
Those stay, except the ones that would replace words of the text that is taken back.

The history of changes lives as long as the file is in the window; it is not saved.
"""

from dataclasses import dataclass, field

from . import diarize, fix

LIMIT = 200   # changes kept for each file


def _others(offers, known):
    """The offers that are not among the known ones (the same objects, not equal ones)."""
    return [offer for offer in offers or [] if not any(offer is one for one in known or [])]


def _same_offer(a, b):
    """The same words in place of the same words, as fix.add_suggestion compares them."""
    return a["count"] == b["count"] and [fix.word_key(word[2]) for word in a["words"]] == [
        fix.word_key(word[2]) for word in b["words"]]


@dataclass
class Change:
    what: str                                     # in Russian, for the menu and the note
    lines: list = field(default_factory=list)     # (Segment, (words, text) before, after)
    first: tuple = None                           # position of the first word replaced
    speakers: list = field(default_factory=list)  # (Word, before, after)
    offers: list = field(default_factory=list)    # (Word, before, after): lists or None
    names: tuple = None                           # ((names, found) before, after), None when the same

    @property
    def redraw(self):
        """False when only names changed: the page then redraws them by itself."""
        return bool(self.lines or self.speakers or self.offers)

    def __bool__(self):
        return self.redraw or self.names is not None

    def apply(self, transcript, segments, back):
        """Take the change back, or (back=False) make it again."""
        old, new = (2, 1) if back else (1, 2)   # places in the tuples: what is there, what comes
        if self.lines:
            fix.drop_reaching(segments, self.first)   # offers found since that no longer fit
        for entry in self.lines:
            segment, (words, text) = entry[0], entry[new]
            segment.words[:] = words
            segment.text = text
        for entry in self.speakers:
            entry[0].speaker = entry[new]
        for entry in self.offers:
            word, comes = entry[0], list(entry[new] or [])
            for offer in _others(word.suggestions, [*(entry[1] or []), *(entry[2] or [])]):
                same = next((one for one in comes if _same_offer(one, offer)), None)
                if same is None:
                    comes.append(offer)
                else:   # found again after it was left: one offer, read by both
                    same["models"].extend(model for model in offer["models"] if model not in same["models"])
            word.suggestions = comes or None
        if self.names is not None:
            names, found = self.names[new - 1]
            transcript.speakers = None if names is None else list(names)
            transcript.speakers_found = found


class Snapshot:
    """The parts of a transcript that a change may touch."""

    def __init__(self, transcript, segments):
        self.transcript, self.segments = transcript, segments
        self.lines = [(list(segment.words), segment.text) for segment in segments]
        self.words = [(word, word.speaker, word.suggestions) for words, _ in self.lines for word in words]
        self.names = self._names()

    def _names(self):
        names = self.transcript.speakers
        return (None if names is None else list(names), self.transcript.speakers_found)

    def change(self, what):
        """What is different now."""
        change = Change(what)
        for index, (segment, (words, text)) in enumerate(zip(self.segments, self.lines)):
            if text != segment.text or len(words) != len(segment.words) or any(
                    a is not b for a, b in zip(words, segment.words)):
                if change.first is None:
                    same = 0
                    while same < min(len(words), len(segment.words)) - 1 and words[same] is segment.words[same]:
                        same += 1
                    change.first = (index, same)
                change.lines.append((segment, (words, text), (list(segment.words), segment.text)))
        for word, speaker, offers in self.words:
            if word.speaker != speaker:
                change.speakers.append((word, speaker, word.speaker))
            if word.suggestions is not offers:
                change.offers.append((word, offers, word.suggestions))
        names = self._names()
        if names != self.names:
            change.names = (self.names, names)
        return change


class UndoStack:
    """The changes of one file: those made, and those taken back (until a new change)."""

    def __init__(self):
        self.made, self.taken_back = [], []

    def add(self, change, join=False):
        """Remember a change. join: it belongs to the one before (one click, several offers left)."""
        if not change:
            return
        self.taken_back.clear()
        if join and self.made and self.made[-1].what == change.what:
            before = self.made[-1]
            if not (before.lines or before.speakers or before.names or change.lines or change.speakers
                    or change.names):
                merged = {id(word): (word, old, new) for word, old, new in before.offers}
                for word, old, new in change.offers:
                    if id(word) in merged:
                        # An offer found between the two was not there before the first.
                        _, first, between = merged[id(word)]
                        old = [*(first or []), *_others(old, between)] or None
                    merged[id(word)] = (word, old, new)
                before.offers = list(merged.values())
                return
        self.made.append(change)
        del self.made[:-LIMIT]

    def give_speakers(self, segments, turns):
        """The speakers were found for the first time: give them also to the words that are out
        of the text now and come back with an undo or a redo. Without this they would have none."""
        shown = [word for segment in segments for word in segment.words]
        inside = {id(word) for word in shown}
        away = {id(word): word for change in [*self.made, *self.taken_back] for _, *sides in change.lines
                for words, _ in sides for word in words if id(word) not in inside}
        if not away or not shown or not turns:
            return
        # The turns have the search's own numbers; the text shows which speaker each one became.
        numbers = {}
        for word, turn in zip(shown, diarize.words_speakers([(word.start, word.end) for word in shown], turns)):
            numbers.setdefault(turn, word.speaker)
        known = [turn for turn in turns if turn.speaker in numbers]   # others have no words in the text
        words = list(away.values())
        for word, turn in zip(words, diarize.words_speakers([(word.start, word.end) for word in words], known)):
            word.speaker = numbers[turn]

    def move(self, transcript, segments, back):
        """Take the last change back, or make the last one taken back again. Returns it, or
        None when there is none."""
        source, target = (self.made, self.taken_back) if back else (self.taken_back, self.made)
        if not source:
            return None
        change = source[-1]
        change.apply(transcript, segments, back)
        target.append(source.pop())
        return change
