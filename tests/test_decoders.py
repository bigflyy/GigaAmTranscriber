"""Greedy CTC and RNNT decoders and the token-to-word step, on small synthetic models."""

import numpy as np
import pytest

from gigaam_app.asr import AsrModel, RnntHead, Word, ctc_decode, letter_groups, letter_key, token_confidence

# ---------------------------------------------------------------- CTC


def one_hot_log_probs(classes, n_classes):
    """Log-probabilities where frame i is certain of class classes[i]."""
    log_probs = np.full((len(classes), n_classes), -20.0, dtype=np.float32)
    log_probs[np.arange(len(classes)), classes] = 0.0
    return log_probs


def test_ctc_merges_repeats_and_drops_blanks():
    blank = 4
    frames = [blank, 1, 1, blank, 1, 2, 2, 2, blank, blank, 3]
    tokens = ctc_decode(one_hot_log_probs(frames, 5), blank)
    # A blank between two equal classes keeps both; the frame is where each token starts.
    assert tokens == [(1, 1), (1, 4), (2, 5), (3, 10)]


def test_ctc_all_blank_gives_nothing():
    assert ctc_decode(one_hot_log_probs([3, 3, 3], 4), blank_id=3) == []


def test_ctc_first_frame_counts():
    assert ctc_decode(one_hot_log_probs([0, 0, 2], 3), blank_id=2) == [(0, 0)]


# ---------------------------------------------------------------- RNNT

HIDDEN, ENC_DIM, JOINT, VOCAB = 6, 5, 7, 4  # VOCAB tokens plus one blank


def write_head(path, seed, blank_bias=0.0):
    """A random prediction + joint network in the layout of tools/export_models.py (torch shapes)."""
    rng = np.random.default_rng(seed)

    def r(*shape):
        return rng.normal(0, 0.8, shape).astype(np.float32)

    out_b = r(VOCAB + 1)
    out_b[VOCAB] += blank_bias
    np.savez(path, embed=r(VOCAB + 1, HIDDEN), w_ih=r(4 * HIDDEN, HIDDEN), w_hh=r(4 * HIDDEN, HIDDEN),
             bias=r(4 * HIDDEN), enc_w=r(JOINT, ENC_DIM), enc_b=r(JOINT), pred_w=r(JOINT, HIDDEN),
             pred_b=r(JOINT), out_w=r(VOCAB + 1, JOINT), out_b=out_b)
    return path


def naive_rnnt_greedy(weights, encoded, blank, max_symbols):
    """Textbook greedy RNNT as GigaAM runs it: full joint with log-softmax at every step,
    and the prediction network re-run for the current label on every step."""
    w = {key: weights[key].astype(np.float64) for key in weights.files}

    def sigmoid(x):
        return 1 / (1 + np.exp(-x))

    def predict(label, state):
        x = np.zeros(HIDDEN) if label is None else w["embed"][label]
        h, c = state
        z = w["w_ih"] @ x + w["w_hh"] @ h + w["bias"]
        i, f, g, o = np.split(z, 4)
        c = sigmoid(f) * c + sigmoid(i) * np.tanh(g)
        h = sigmoid(o) * np.tanh(c)
        return h, (h, c)

    zero_state = (np.zeros(HIDDEN), np.zeros(HIDDEN))
    state, label, tokens = zero_state, None, []
    for frame in range(encoded.shape[0]):
        for _ in range(max_symbols):
            out, new_state = predict(label, state)
            joint = np.maximum(w["enc_w"] @ encoded[frame] + w["enc_b"] + w["pred_w"] @ out + w["pred_b"], 0)
            logits = w["out_w"] @ joint + w["out_b"]
            log_probs = logits - np.log(np.exp(logits - logits.max()).sum()) - logits.max()
            token = int(log_probs.argmax())
            if token == blank:
                break
            tokens.append((token, frame))
            state, label = new_state, token
    return tokens


@pytest.mark.parametrize("seed", range(12))
@pytest.mark.parametrize("blank_bias", [-2.0, 0.0, 2.0])
def test_rnnt_fast_decoder_equals_naive(tmp_path, seed, blank_bias):
    path = write_head(tmp_path / "head.npz", seed, blank_bias)
    encoded = np.random.default_rng(100 + seed).normal(0, 1, (40, ENC_DIM)).astype(np.float32)
    fast = RnntHead(path, blank_id=VOCAB, max_symbols_per_frame=3).decode(encoded)
    assert fast == naive_rnnt_greedy(np.load(path), encoded, VOCAB, max_symbols=3)


def test_rnnt_max_symbols_per_frame_caps_emissions(tmp_path):
    # A strongly negative blank bias makes every step emit a token.
    path = write_head(tmp_path / "head.npz", seed=1, blank_bias=-50.0)
    encoded = np.zeros((4, ENC_DIM), dtype=np.float32)
    tokens = RnntHead(path, blank_id=VOCAB, max_symbols_per_frame=2).decode(encoded)
    assert [frame for _, frame in tokens] == [0, 0, 1, 1, 2, 2, 3, 3]


def test_rnnt_all_blank(tmp_path):
    path = write_head(tmp_path / "head.npz", seed=2, blank_bias=50.0)
    assert RnntHead(path, blank_id=VOCAB).decode(np.ones((10, ENC_DIM), np.float32)) == []


# ---------------------------------------------------------------- words


def bare_model(vocab, frame_seconds=0.04, name="v3_e2e_rnnt"):
    """An AsrModel with only what words() needs, without loading any ONNX file."""
    model = object.__new__(AsrModel)
    model.vocab = vocab
    model.frame_seconds = frame_seconds
    model.name = name
    return model


def test_words_from_sentencepiece_pieces():
    model = bare_model(["▁при", "вет", "▁мир", ",", "▁", "!"])
    tokens = [(0, 2), (1, 3), (2, 10), (3, 11), (4, 20), (5, 21)]
    words = model.words(tokens, offset_seconds=1.0)
    # A lone marker piece starts a word; the "!" after it becomes that word.
    assert words == [Word(1.08, 1.16, "привет"), Word(1.4, 1.48, "мир,"), Word(1.84, 1.88, "!")]


def test_words_from_character_vocabulary():
    model = bare_model([" ", "д", "а", "н", "е", "т"])
    tokens = [(0, 0), (1, 1), (2, 2), (0, 3), (3, 5), (4, 6), (5, 9), (0, 10)]
    words = model.words(tokens, offset_seconds=0.0)
    assert [w.text for w in words] == ["да", "нет"]
    # Leading and trailing spaces do not stretch the word times.
    assert (words[0].start, words[0].end) == (0.04, 0.12)
    assert (words[1].start, words[1].end) == (0.2, 0.4)


def test_words_empty():
    assert bare_model(["▁a"]).words([], 3.0) == []


# ---------------------------------------------------------------- word confidence (plan 03 B2)


def test_letter_groups_join_case_and_punctuation_variants():
    vocab = ["<unk>", ".", ",", "▁", "▁вы", "▁Вы", "▁вы,", "ть", "blank"]
    groups = letter_groups(vocab, blank_id=8)
    assert letter_key("▁Вы,") == letter_key("▁вы") == "▁вы"
    assert groups[1] is None and groups[2] is None and groups[3] is None and groups[8] is None
    assert sorted(groups[5].tolist()) == [4, 5, 6]
    assert groups[7].tolist() == [7]


def test_token_confidence_leaves_out_blank_and_adds_up_the_group():
    vocab = ["▁да", "▁Да", "▁нет", "."]
    blank = 4
    groups = letter_groups(vocab + ["<blank>"], blank)
    probabilities = np.array([0.2, 0.2, 0.1, 0.0, 0.5])
    # (0.2 + 0.2) / (1 - 0.5): the case variants count together, blank does not count.
    assert token_confidence(probabilities, 1, groups, blank) == pytest.approx(0.8)
    assert token_confidence(probabilities, 3, groups, blank) is None


def test_ctc_with_groups_gives_each_token_its_confidence():
    vocab = ["▁да", "▁нет", "."]
    blank = 3
    groups = letter_groups(vocab + ["<blank>"], blank)
    probabilities = np.array([[0.9, 0.05, 0.0, 0.05],
                              [0.0, 0.0, 0.0, 1.0],
                              [0.1, 0.6, 0.0, 0.3],
                              [0.0, 0.0, 0.8, 0.2]])
    tokens = ctc_decode(np.log(probabilities + 1e-12), blank, groups)
    assert [(t, f) for t, f, _ in tokens] == [(0, 0), (1, 2), (2, 3)]
    assert tokens[0][2] == pytest.approx(0.9 / 0.95)
    assert tokens[1][2] == pytest.approx(0.6 / 0.7)
    assert tokens[2][2] is None


@pytest.mark.parametrize("seed", range(4))
def test_rnnt_with_groups_keeps_the_same_tokens_and_gives_the_softmax(tmp_path, seed):
    path = write_head(tmp_path / "head.npz", seed)
    encoded = np.random.default_rng(200 + seed).normal(0, 1, (30, ENC_DIM)).astype(np.float32)
    head = RnntHead(path, blank_id=VOCAB, max_symbols_per_frame=3)
    groups = [np.array([token]) for token in range(VOCAB)] + [None]
    with_confidence = head.decode(encoded, groups)
    assert [(t, f) for t, f, _ in with_confidence] == head.decode(encoded)
    assert all(0.0 < p <= 1.0 for _, _, p in with_confidence)


def test_word_confidence_is_the_lowest_of_its_letter_tokens():
    model = bare_model(["▁при", "вет", ",", "▁мир"])
    tokens = [(0, 1, 0.9), (1, 2, 0.6), (2, 3, None), (3, 5, 0.99)]
    words = model.words(tokens, offset_seconds=0.0)
    assert [(w.text, w.confidence) for w in words] == [("привет,", 0.6), ("мир", 0.99)]
    assert bare_model(["▁a"]).words([(0, 0)], 0.0)[0].confidence is None


def test_v4_word_confidence_is_put_on_the_v3_scale():
    # Plan 09 C2: v4's 0.906 and 0.73 count as v3's thresholds 0.97 and 0.80; v3 is unchanged.
    tokens = [(0, 0, 0.906), (1, 1, 0.73), (2, 2, 1.0), (3, 3, 0.0), (4, 4, 0.818)]
    vocab = ["▁a", "▁b", "▁c", "▁d", "▁e"]
    v4 = [w.confidence for w in bare_model(vocab, name="v4_rnnt").words(tokens, 0.0)]
    assert v4 == [0.97, 0.8, 1.0, 0.0, 0.885]
    assert [w.confidence for w in bare_model(vocab).words(tokens, 0.0)] == [0.906, 0.73, 1.0, 0.0, 0.818]
    ctc = [w.confidence for w in bare_model(vocab, name="v4_ctc").words(tokens[:2], 0.0)]
    assert ctc[0] > 0.97 and 0.8 < ctc[1] < 0.97
