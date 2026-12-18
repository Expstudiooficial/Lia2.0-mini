"""Text -> phonemes.  Pure code + a pronunciation dictionary (CMUdict, BSD
licence, see data/CMUDICT-LICENSE).  No trained model anywhere.

Output: list of phrases; each phrase is a list of words; each word is
(text, [(phone, stress)], is_content_word).
"""
from __future__ import annotations

import gzip
import os
import re

_DATA = os.path.join(os.path.dirname(__file__), "data", "cmudict.txt.gz")
_LEX: dict[str, list[str]] | None = None

VOWELS = {"AA", "AE", "AH", "AO", "AW", "AY", "EH", "ER", "EY", "IH", "IY",
          "OW", "OY", "UH", "UW"}

FUNCTION = set("""a an the and or but if of to in on at by for with from as is
are was were be been am i you he she it we they me him her us them my your his
its our their this that these those do does did not no so than then there
here what which who whom whose when where how all any some can could will would
shall should may might must have has had just up out off over into onto""".split())

_ONES = ("zero one two three four five six seven eight nine ten eleven twelve "
         "thirteen fourteen fifteen sixteen seventeen eighteen nineteen").split()
_TENS = "_ _ twenty thirty forty fifty sixty seventy eighty ninety".split()
_ORD = {"one": "first", "two": "second", "three": "third", "five": "fifth",
        "eight": "eighth", "nine": "ninth", "twelve": "twelfth"}

ABBREV = {"mr": "mister", "mrs": "missus", "ms": "miz", "dr": "doctor",
          "st": "saint", "vs": "versus", "etc": "et cetera", "ai": "A I",
          "pi": "pie", "ok": "okay", "lia": "lia", "ntoc": "N T O C"}

# words the dictionary lacks or says oddly, in ARPAbet
EXTRA = {
    "lia": "L IY1 AH0", "luna": "L UW1 N AH0", "exp": "EH1 K S P",
    "okay": "OW2 K EY1", "gemini": "JH EH1 M AH0 N AY2",
}


def _lexicon():
    global _LEX
    if _LEX is None:
        _LEX = {}
        with gzip.open(_DATA, "rt", encoding="latin-1") as f:
            for line in f:
                w, _, ph = line.partition(" ")
                _LEX[w] = ph.split()
        for w, ph in EXTRA.items():
            _LEX[w] = ph.split()
    return _LEX


def num_words(n: int) -> str:
    if n < 0:
        return "minus " + num_words(-n)
    if n < 20:
        return _ONES[n]
    if n < 100:
        return _TENS[n // 10] + ("" if n % 10 == 0 else " " + _ONES[n % 10])
    if n < 1000:
        r = n % 100
        return _ONES[n // 100] + " hundred" + ("" if r == 0 else " " + num_words(r))
    for div, name in ((10**9, "billion"), (10**6, "million"), (1000, "thousand")):
        if n >= div:
            r = n % div
            return num_words(n // div) + " " + name + ("" if r == 0 else " " + num_words(r))
    return str(n)


def _year(n: int) -> str:
    if 1100 <= n <= 1999 or 2010 <= n <= 2099:
        hi, lo = divmod(n, 100)
        return num_words(hi) + " " + ("hundred" if lo == 0 else
                                       ("oh " + _ONES[lo] if lo < 10 else num_words(lo)))
    return num_words(n)


def _ordinal(n: int) -> str:
    w = num_words(n).split()
    last = w[-1]
    if last in _ORD:
        w[-1] = _ORD[last]
    elif last.endswith("y"):
        w[-1] = last[:-1] + "ieth"
    else:
        w[-1] = last + "th"
    return " ".join(w)


def normalize(text: str) -> str:
    t = text.replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"')
    t = t.replace("—", ", ").replace("–", ", ").replace("…", ". ")
    t = re.sub(r"\$(\d+)(?:\.(\d\d))?", lambda m: m.group(1) + " dollars" +
               (" and " + m.group(2) + " cents" if m.group(2) else ""), t)
    t = re.sub(r"(\d+)%", r"\1 percent", t)
    t = re.sub(r"(\d+)(st|nd|rd|th)\b", lambda m: _ordinal(int(m.group(1))), t)
    t = re.sub(r"(\d+)\.(\d+)", lambda m: m.group(1) + " point " + " ".join(m.group(2)), t)
    t = re.sub(r"\b(1[1-9]\d\d|20\d\d)\b", lambda m: _year(int(m.group(1))), t)
    t = re.sub(r"\d+", lambda m: num_words(int(m.group(0).lstrip("0") or "0")), t)
    t = t.replace("&", " and ").replace("+", " plus ").replace("@", " at ")
    return t


# ---------------------------------------------------------------------------
# letter-to-sound fallback for words the dictionary lacks
_RULES = [  # (pattern, phones) tried longest-first at each position
    ("tion", "SH AH0 N"), ("sion", "ZH AH0 N"), ("ture", "CH ER0"), ("ough", "AO"),
    ("eigh", "EY"), ("igh", "AY"), ("tch", "CH"), ("dge", "JH"), ("sch", "S K"),
    ("ph", "F"), ("sh", "SH"), ("ch", "CH"), ("th", "TH"), ("wh", "W"), ("ck", "K"),
    ("ng", "NG"), ("qu", "K W"), ("kn", "N"), ("wr", "R"), ("gh", ""),
    ("ee", "IY"), ("ea", "IY"), ("oo", "UW"), ("ou", "AW"), ("ow", "OW"), ("oi", "OY"),
    ("oy", "OY"), ("ai", "EY"), ("ay", "EY"), ("au", "AO"), ("aw", "AO"), ("ei", "EY"),
    ("ie", "IY"), ("ue", "UW"), ("ew", "UW"), ("oa", "OW"), ("ar", "AA R"),
    ("er", "ER"), ("ir", "ER"), ("ur", "ER"), ("or", "AO R"),
    ("a", "AE"), ("e", "EH"), ("i", "IH"), ("o", "AA"), ("u", "AH"), ("y", "IY"),
    ("b", "B"), ("c", "K"), ("d", "D"), ("f", "F"), ("g", "G"), ("h", "HH"),
    ("j", "JH"), ("k", "K"), ("l", "L"), ("m", "M"), ("n", "N"), ("p", "P"),
    ("q", "K"), ("r", "R"), ("s", "S"), ("t", "T"), ("v", "V"), ("w", "W"),
    ("x", "K S"), ("z", "Z"),
]
_LONG = {"a": "EY", "e": "IY", "i": "AY", "o": "OW", "u": "UW"}


def _rules(word: str) -> list[str]:
    w = word.lower()
    out: list[str] = []
    i = 0
    magic_e = len(w) >= 3 and w.endswith("e") and w[-2] not in "aeiouy" and w[-3] in "aeiou"
    while i < len(w):
        if magic_e and i == len(w) - 3:
            out.append(_LONG[w[i]])
            i += 1
            continue
        if magic_e and i == len(w) - 1:
            break
        if w[i] == "c" and i + 1 < len(w) and w[i + 1] in "eiy":
            out.append("S"); i += 1; continue
        if w[i] == "y" and i == 0:
            out.append("Y"); i += 1; continue
        if w[i] == "y" and i == len(w) - 1 and len(w) <= 3:
            out.append("AY"); i += 1; continue
        for pat, ph in _RULES:
            if w.startswith(pat, i):
                out.extend(ph.split())
                i += len(pat)
                break
        else:
            i += 1
    # stress the first vowel, reduce the rest that are lax
    res, stressed = [], False
    for p in out:
        if p in VOWELS:
            if not stressed:
                res.append(p + "1"); stressed = True
            else:
                res.append(("AH" if p in ("AE", "EH", "AA", "AH") else p) + "0")
        else:
            res.append(p)
    return res


def _spell(word: str) -> list[str]:
    names = {"a": "EY1", "b": "B IY1", "c": "S IY1", "d": "D IY1", "e": "IY1",
             "f": "EH1 F", "g": "JH IY1", "h": "EY1 CH", "i": "AY1", "j": "JH EY1",
             "k": "K EY1", "l": "EH1 L", "m": "EH1 M", "n": "EH1 N", "o": "OW1",
             "p": "P IY1", "q": "K Y UW1", "r": "AA1 R", "s": "EH1 S", "t": "T IY1",
             "u": "Y UW1", "v": "V IY1", "w": "D AH1 B AH0 L Y UW0", "x": "EH1 K S",
             "y": "W AY1", "z": "Z IY1"}
    out = []
    for c in word.lower():
        out += names.get(c, "").split()
    return out


def word_phones(word: str) -> list[str]:
    lex = _lexicon()
    w = word.lower().strip("'")
    if w in lex:
        return list(lex[w])
    if word.isupper() and 1 < len(word) <= 5 and not any(v in w for v in "aeiou"):
        return _spell(w)
    for suf, add in (("'s", ["Z"]), ("s", ["Z"]), ("es", ["IH0", "Z"]), ("ed", ["D"]),
                     ("ing", ["IH0", "NG"]), ("ly", ["L", "IY0"]), ("er", ["ER0"]),
                     ("est", ["AH0", "S", "T"]), ("ness", ["N", "AH0", "S"])):
        if w.endswith(suf) and w[:-len(suf)] in lex:
            base = list(lex[w[:-len(suf)]])
            if suf in ("s", "'s") and base[-1] in ("P", "T", "K", "F", "TH"):
                add = ["S"]
            if suf == "ed" and base[-1] in ("P", "K", "F", "S", "SH", "CH", "TH"):
                add = ["T"]
            if suf == "ed" and base[-1] in ("T", "D"):
                add = ["IH0", "D"]
            return base + add
    if len(w) == 1:
        return _spell(w)
    return _rules(w)


def to_phrases(text: str):
    """Returns [(phrase_words, end_punct)] where phrase_words =
    [(word, [(phone, stress)], content)]"""
    t = normalize(text)
    for k, v in ABBREV.items():
        t = re.sub(r"\b%s\b\.?" % k, v, t, flags=re.I)
    chunks = re.split(r"([.,;:!?]+)", t)
    phrases = []
    for i in range(0, len(chunks), 2):
        words = re.findall(r"[A-Za-z']+", chunks[i])
        punct = chunks[i + 1] if i + 1 < len(chunks) else "."
        if not words:
            continue
        out = []
        for w in words:
            ph = word_phones(w)
            seq = []
            for p in ph:
                m = re.match(r"([A-Z]+)([012])?$", p)
                if not m:
                    continue
                seq.append((m.group(1), int(m.group(2)) if m.group(2) else -1))
            if seq:
                out.append((w, seq, w.lower() not in FUNCTION))
        if out:
            phrases.append((out, punct[-1] if punct else "."))
    return phrases
