"""
TR-FinSent: reference scorer for the Turkish Financial Sentiment Lexicon.

Usage
-----
    from trfinsent import TRFinSent
    tf = TRFinSent()                         # loads dictionary/TR-FinSent.csv
    tf.score("Hisse tavan oldu 🚀🚀")         # single text
    tf.score_many(texts, method="simple")    # batch scoring -> DataFrame

Scoring methods
---------------
    "simple" (default) : tone = P - N,              suspicious = S
    "ratio"            : tone = (P - N) / (P + N),  suspicious = S / n_tokens
    "tfidf"            : Loughran & McDonald (2011) weighting; IDF is estimated
                         on the corpus passed to score_many()

License: MIT (code); the lexicon is licensed under CC BY 4.0.
Cite: Sevinç, D. & Coşkun, M. (2026). Applied Economics, 58(18), 3490-3502.
      https://doi.org/10.1080/00036846.2025.2486791
"""

from __future__ import annotations

import math
import os
import re
import sys
import types
import typing
import unicodedata
import warnings
from collections import Counter, defaultdict

import pandas as pd

__version__ = "1.0.0"

_HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_LEXICON = os.path.join(_HERE, "dictionary", "TR-FinSent.csv")
DEFAULT_ANTONYMS = os.path.join(_HERE, "dictionary", "TR-FinSent_antonyms.csv")

# ---------------------------------------------------------------------------
# Zemberek (optional). zemberek-python depends on an antlr4 runtime that
# imports `typing.io`, removed in Python 3.12; the shim below restores it.
# ---------------------------------------------------------------------------
if "typing.io" not in sys.modules:
    _tio = types.ModuleType("typing.io")
    _tio.TextIO = typing.TextIO
    sys.modules["typing.io"] = _tio

_MORPHOLOGY = None


def _get_morphology():
    """Load the Zemberek morphology model once."""
    global _MORPHOLOGY
    if _MORPHOLOGY is None:
        import logging
        logging.getLogger("zemberek").setLevel(logging.ERROR)
        from zemberek import TurkishMorphology
        _MORPHOLOGY = TurkishMorphology.create_with_defaults()
    return _MORPHOLOGY


def zemberek_available() -> bool:
    try:
        _get_morphology()
        return True
    except Exception:
        return False


# ---------------------------------------------------------------------------
# Text normalization
# ---------------------------------------------------------------------------
_VS16 = "️"  # emoji variation selector


def tr_lower(text: str) -> str:
    """Turkish-aware lowercasing (I -> ı, İ -> i)."""
    return text.replace("I", "ı").replace("İ", "i").lower()


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFC", str(text))
    return tr_lower(text.replace(_VS16, ""))


def _plain(s: str) -> str:
    """Strip circumflexes (kâr -> kar)."""
    return s.replace("â", "a").replace("î", "i").replace("û", "u")


_URL = re.compile(r"https?://\S+|www\.\S+")
_MENTION = re.compile(r"@\w+")
_TAG = re.compile(r"[#$]\w+")
# A number is removed together with its case suffix ("3'te", "100’de", "5te"),
# so that no stray suffix (e.g. "te", a lexicon entry) is left behind.
_NUM_SUFFIX = re.compile(r"\d+(?:[.,]\d+)*(?:\s*['’`]\s*[a-zçğıöşüâîû]+|[a-zçğıöşüâîû]{1,4}\b)?")
_NONLETTER = re.compile(r"[^a-zçğıöşüâîû\s]")
_SPACES = re.compile(r"\s+")


def clean(text: str) -> str:
    """Remove URLs, @mentions, #hashtags, $cashtags, numbers (with suffix) and
    non-letter characters. Emojis and emoticons are matched before this step."""
    text = _URL.sub(" ", text)
    text = _MENTION.sub(" ", text)
    text = _TAG.sub(" ", text)
    text = _NUM_SUFFIX.sub(" ", text)
    text = _NONLETTER.sub(" ", text)
    return _SPACES.sub(" ", text).strip()


# ---------------------------------------------------------------------------
# Lemma keys
#   key = lemma [+ meaning-changing derivations] [+NEG]
#   e.g. düştü -> "düşmek"; düşmedi -> "düşmek+NEG"; başarısız -> "başarı|Without"
# ---------------------------------------------------------------------------
KEEP_DERIV = {"Without", "With", "Ness", "Agt", "Become", "Acquire", "Related",
              "Dim", "JustLike", "Ly", "Rel", "FitFor"}
NEG_MORPH = {"Neg", "Unable"}
POS_TAGS = {"Noun", "Verb", "Adj", "Adv", "Conj", "Interj", "Postp", "Det", "Num",
            "Pron", "Ques", "Dup", "Punc", "Abbrv"}
# Morphemes allowed in a citation (dictionary) form.
BARE_OK = POS_TAGS | {"A3sg", "Pnon", "Nom", "Inf1", "Inf2", "Inf3", "Zero"} | KEEP_DERIV | NEG_MORPH


def _analysis_key(analysis, surface: str):
    """Return (key, is_citation_form) for a Zemberek analysis."""
    if analysis is None or analysis.is_unknown():
        return surface, False
    ids = [m.morpheme.id_ for m in analysis.morpheme_data_list]
    lemma = _plain(tr_lower(analysis.item.lemma))
    derivs = [i for i in ids[1:] if i in KEEP_DERIV]
    neg = any(i in NEG_MORPH for i in ids)
    key = lemma + "".join("|" + d for d in derivs) + ("+NEG" if neg else "")
    return key, all(i in BARE_OK for i in ids)


_WORD_CACHE: dict = {}


def analyze_word(token: str):
    """Context-free, cached analysis of a single token."""
    hit = _WORD_CACHE.get(token)
    if hit is None:
        hit = analyze_tokens([token], context=True)[0]
        _WORD_CACHE[token] = hit
    return hit


def analyze_tokens(tokens: list[str], context: bool = True):
    """Analyze tokens with Zemberek; returns [(surface, key, is_citation_form)].
    context=True : sentence-level disambiguation (slow).
    context=False: token-level cached analysis (fast)."""
    if not tokens:
        return []
    if not context:
        return [analyze_word(t) for t in tokens]
    sa = _get_morphology().analyze_and_disambiguate(" ".join(tokens))
    out = []
    for sw in sa:
        surf = _plain(tr_lower(sw.word_analysis.inp))
        key, bare = _analysis_key(sw.best_analysis, surf)
        out.append((surf, key, bare))
    return out


def entry_keys(entry: str):
    """Derive (Lemma, MatchType) for a lexicon entry.

    Single-word entries in citation form ("düşmek", "başarısız") match all
    inflected forms of their lemma (MatchType = "lemma"); inflected entries
    ("bilerek", "olmaz") match their surface form only ("surface"). Each token
    of a multi-word entry is matched by its lemma key.
    """
    toks = clean(normalize(entry)).split()
    if not toks:
        return "", "surface"
    analyzed = analyze_tokens(toks, context=False)
    if len(analyzed) == 1:
        surf, key, bare = analyzed[0]
        return (key, "lemma") if bare else (surf, "surface")
    return " ".join(k for _, k, _ in analyzed), "lemma"


# ---------------------------------------------------------------------------
# Lexicon and matching
# ---------------------------------------------------------------------------
def _categories(row) -> frozenset:
    """Category set from Polarity (1 / -1 / 0) and Suspicious (1 / 0)."""
    cats = set()
    if int(row["Polarity"]) == 1:
        cats.add("Positive")
    elif int(row["Polarity"]) == -1:
        cats.add("Negative")
    if int(row["Suspicious"]) == 1:
        cats.add("Suspicious")
    return frozenset(cats)


class TRFinSent:
    """Lexicon-based scorer.

    Parameters
    ----------
    lexicon_path : path to the lexicon CSV (default: dictionary/TR-FinSent.csv)
    use_lemma    : lemma-based matching via Zemberek; falls back to surface
                   matching if Zemberek is unavailable
    context      : False (default) = token-level cached analysis, consistent
                   with how lexicon keys were derived; True = sentence-level
                   disambiguation (slower)
    """

    def __init__(self, lexicon_path: str | None = None, use_lemma: bool = True,
                 context: bool = False):
        self.context = bool(context)
        lex = pd.read_csv(lexicon_path or DEFAULT_LEXICON,
                          dtype={"Word": str, "Lemma": str}, keep_default_na=False)
        lex["Polarity"] = pd.to_numeric(lex["Polarity"], errors="coerce").fillna(0).astype(int)
        lex["Suspicious"] = pd.to_numeric(lex["Suspicious"], errors="coerce").fillna(0).astype(int)
        lex = lex[(lex["Polarity"] != 0) | (lex["Suspicious"] == 1)].reset_index(drop=True)
        self.lexicon = lex

        self.use_lemma = bool(use_lemma)
        if self.use_lemma and not zemberek_available():
            warnings.warn("zemberek-python not found; falling back to surface matching "
                          "(pip install zemberek-python).", RuntimeWarning)
            self.use_lemma = False

        self._cats = [_categories(r) for _, r in lex.iterrows()]

        # Emojis and emoticons: one regex, longest pattern first.
        self._sym_index = {normalize(w): i for i, w in enumerate(lex["Word"])
                           if lex.at[i, "Type"] in ("emoji", "emoticon")}
        pats = sorted(self._sym_index, key=len, reverse=True)
        self._sym_re = re.compile("|".join(re.escape(p) for p in pats)) if pats else None

        # Words and phrases.
        self._single_surface = defaultdict(list)
        self._single_key = defaultdict(list)
        self._phrases = defaultdict(list)  # first item -> [(keys, surfaces, entry_id)]
        for i, r in lex.iterrows():
            if r["Type"] in ("emoji", "emoticon"):
                continue
            surf_toks = clean(normalize(r["Word"])).split()
            if not surf_toks:
                continue
            if len(surf_toks) == 1:
                self._single_surface[surf_toks[0]].append(i)
                if self.use_lemma and r["MatchType"] == "lemma" and r["Lemma"]:
                    self._single_key[r["Lemma"]].append(i)
            else:
                items = r["Lemma"].split() if (self.use_lemma and r["Lemma"]) else surf_toks
                if len(items) != len(surf_toks):
                    items = surf_toks
                self._phrases[items[0]].append((tuple(items), tuple(surf_toks), i))
                if self.use_lemma:
                    self._phrases[surf_toks[0]].append((tuple(surf_toks), tuple(surf_toks), i))
        for k in self._phrases:
            self._phrases[k].sort(key=lambda x: len(x[0]), reverse=True)

    # ---------------------------------------------------------------- matching
    def _tokens(self, text: str):
        toks = clean(text).split()
        if self.use_lemma:
            return [(s, k) for s, k, _ in analyze_tokens(toks, context=self.context)]
        return [(s, s) for s in toks]

    def matches(self, text: str) -> dict:
        """Return {"entries": [(entry_id, categories), ...], "n_tokens": int}.
        Phrases are matched greedily (longest first); tokens inside a matched
        phrase are not counted again. A token contributes at most once per category.
        """
        t = normalize(text)
        hits, n_sym = [], 0
        if self._sym_re is not None:
            for m in self._sym_re.finditer(t):
                idx = self._sym_index[m.group(0)]
                hits.append((idx, self._cats[idx]))
                n_sym += 1
            t = self._sym_re.sub(" ", t)
        toks = self._tokens(t)
        i = 0
        while i < len(toks):
            surf, key = toks[i]
            matched = False
            for first in {key, surf}:
                for items, surf_items, idx in self._phrases.get(first, ()):
                    L = len(items)
                    if i + L <= len(toks) and all(
                            toks[i + j][1] == items[j] or toks[i + j][0] == surf_items[j]
                            for j in range(L)):
                        hits.append((idx, self._cats[idx]))
                        i += L
                        matched = True
                        break
                if matched:
                    break
            if matched:
                continue
            ids = set(self._single_surface.get(surf, ())) | set(self._single_key.get(key, ()))
            seen = set()
            for idx in sorted(ids):
                new = self._cats[idx] - seen
                if new:
                    hits.append((idx, frozenset(new)))
                    seen |= new
            i += 1
        return {"entries": hits, "n_tokens": len(toks) + n_sym}

    # ----------------------------------------------------------------- scoring
    @staticmethod
    def _counts(entries):
        c = Counter(cat for _, cats in entries for cat in cats)
        return c["Positive"], c["Negative"], c["Suspicious"]

    def score(self, text: str) -> dict:
        """Counts, 'simple' and 'ratio' scores, and matched entries for one text."""
        m = self.matches(text)
        P, N, S = self._counts(m["entries"])
        n = m["n_tokens"]
        return {
            "pos": P, "neg": N, "sus": S, "n_tokens": n,
            "score_simple": P - N,
            "score_ratio": (P - N) / (P + N) if (P + N) else 0.0,
            "sus_simple": S,
            "sus_ratio": S / n if n else 0.0,
            "matched": [self.lexicon.at[i, "Word"] for i, _ in m["entries"]],
        }

    def score_many(self, texts, method: str = "simple", show_progress: bool = False) -> pd.DataFrame:
        """Score a sequence of texts.
        Returns columns: pos, neg, sus, n_tokens, score, sus_score.
        """
        if method not in ("simple", "ratio", "tfidf"):
            raise ValueError("method must be 'simple', 'ratio' or 'tfidf'")
        texts = list(texts)
        it = texts
        if show_progress:
            try:
                from tqdm.auto import tqdm
                it = tqdm(texts)
            except ImportError:
                pass
        rows = [self.matches(t) for t in it]
        counts = [self._counts(r["entries"]) for r in rows]
        out = pd.DataFrame(counts, columns=["pos", "neg", "sus"])
        out["n_tokens"] = [r["n_tokens"] for r in rows]
        if method == "simple":
            out["score"] = out["pos"] - out["neg"]
            out["sus_score"] = out["sus"]
        elif method == "ratio":
            pn = out["pos"] + out["neg"]
            out["score"] = ((out["pos"] - out["neg"]) / pn).where(pn > 0, 0.0)
            out["sus_score"] = (out["sus"] / out["n_tokens"]).where(out["n_tokens"] > 0, 0.0)
        else:
            out["score"], out["sus_score"] = self._tfidf(rows)
        return out

    def _tfidf(self, rows):
        """Loughran & McDonald (2011) weight:
            w_ij = (1 + ln tf_ij) / (1 + ln a_j) * ln(N / df_i)
        tf_ij: frequency of entry i in text j; a_j: tokens in text j;
        N: number of texts; df_i: number of texts containing entry i.
        """
        N = len(rows)
        df = Counter()
        for r in rows:
            df.update({i for i, _ in r["entries"]})
        tone, sus = [], []
        for r in rows:
            tf = Counter(i for i, _ in r["entries"])
            cats_of = {}
            for i, c in r["entries"]:
                cats_of[i] = cats_of.get(i, frozenset()) | c
            a = max(r["n_tokens"], 1)
            s_tone = s_sus = 0.0
            for idx, f in tf.items():
                w = (1 + math.log(f)) / (1 + math.log(a)) * math.log(N / df[idx])
                cats = cats_of[idx]
                s_tone += w if "Positive" in cats else -w if "Negative" in cats else 0.0
                s_sus += w if "Suspicious" in cats else 0.0
            tone.append(s_tone)
            sus.append(s_sus)
        return tone, sus


def antonym_conflicts(lexicon_path: str | None = None, antonyms_path: str | None = None) -> pd.DataFrame:
    """Return antonym pairs whose members do not have opposite polarity
    (empty DataFrame = consistent)."""
    lex = pd.read_csv(lexicon_path or DEFAULT_LEXICON, keep_default_na=False).set_index("Word")
    ant = pd.read_csv(antonyms_path or DEFAULT_ANTONYMS, keep_default_na=False)

    def pol(w):
        if w not in lex.index:
            return "missing"
        p = int(lex.loc[w, "Polarity"])
        return "positive" if p == 1 else "negative" if p == -1 else "none"

    rows = []
    for _, r in ant.iterrows():
        a, b = pol(r["Word_A"]), pol(r["Word_B"])
        if {a, b} != {"positive", "negative"}:
            rows.append({"Word_A": r["Word_A"], "polarity_A": a, "Word_B": r["Word_B"], "polarity_B": b})
    return pd.DataFrame(rows, columns=["Word_A", "polarity_A", "Word_B", "polarity_B"])


if __name__ == "__main__":
    tf = TRFinSent()
    for s in sys.argv[1:] or ["Hisse bugün tavan oldu 🚀🚀", "Kötü bilanço geldi, taban serisi başlar"]:
        print(s, "->", tf.score(s))
