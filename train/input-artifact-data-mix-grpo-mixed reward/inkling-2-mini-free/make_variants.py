# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
"""Degraded and with-context variants of funding statements.

Rebuilds the variant generator behind `cometadata/funding-entity-extraction-dataset-mix`
(`train_degraded.jsonl` and friends). The original scripts are lost; everything here was
recovered from the data (see `validate`).

Recovered structure of a degraded row:
  * tier ~ uniform over mild / medium / heavy / combined, drawn independently for the
    clean and the with-context variant of a statement;
  * families: mild 1-2, medium 2-3, heavy 3-4 (uniform count, uniform subset), combined
    all 5; listed and applied in the order pdf_extraction, ocr, markup_residue, encoding,
    normalization (OCR misreads the "-" of a PDF line break, encoding mangles PDF
    superscripts, normalization drops zero-width characters inside markup tags);
  * per-character / per-space / per-word rates for pdf_extraction, ocr, encoding and
    normalization; a per-row count of operations for markup_residue and for PDF
    superscript markers (with-context rows get the same count as bare rows);
  * `augmentation = {tier, degradations_applied, seed}`; `funders` is never touched.

Script-aware extensions (the existing data is English only) are documented next to each
family below.

Subcommands:
  validate  degrade the existing originals with their recorded tier and families and
            compare artifact profiles with the existing degraded rows
  demo      before/after examples for a gold JSONL (e.g. the non-English stand-ins)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import statistics
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
WORK_DIR = SCRIPT_DIR.parent / "work"

FAMILIES = ("pdf_extraction", "ocr", "markup_residue", "encoding", "normalization")
TIERS = ("mild", "medium", "heavy", "combined")
TIER_FAMILY_COUNTS = {"mild": (1, 2), "medium": (2, 3), "heavy": (3, 4), "combined": (5, 5)}

# Per-tier parameters, calibrated against the existing degraded rows (see `validate`).
#   pdf:    hyph = P(line-break hyphen) per alphabetic word of >= 6 letters,
#           sup = (min, max) superscript markers per row,
#           space = P(drop) per space, numspace = extra P(drop) for spaces next to a digit
#   ocr:    conf = P(confusion) per confusable character, case = P(case flip) per letter
#   markup: wraps / lone / latex / ent = (min, max) per row, ent_extra = P(one more entity),
#           amp = P(an entity's "&" is escaped again)
#   enc:    lig = P(ligature) per fi/fl/ff/ffi/ffl, moji = P(mojibake) per non-ASCII char,
#           drop = P(diacritic dropped) per decomposable letter
#   norm:   multi / nbsp / tab / nl = P per space, zw = P(zero-width insert) per character
PARAMS = {
    "mild": {
        "pdf": {"hyph": 0.025, "sup": (1, 1), "space": 0.036, "numspace": 0.06},
        "ocr": {"conf": 0.035, "case": 0.019},
        "markup": {"wraps": (1, 1), "lone": (0, 1), "latex": (0, 1), "ent": (1, 1), "ent_extra": 0.27, "amp": 0.12},
        "enc": {"lig": 0.06, "moji": 0.045, "drop": 0.06},
        "norm": {"multi": 0.038, "nbsp": 0.038, "tab": 0.010, "nl": 0.007, "zw": 0.014},
    },
    "medium": {
        "pdf": {"hyph": 0.05, "sup": (1, 2), "space": 0.054, "numspace": 0.07},
        "ocr": {"conf": 0.058, "case": 0.0335},
        "markup": {"wraps": (1, 2), "lone": (0, 1), "latex": (1, 2), "ent": (1, 1), "ent_extra": 0.27, "amp": 0.18},
        "enc": {"lig": 0.25, "moji": 0.10, "drop": 0.08},
        "norm": {"multi": 0.055, "nbsp": 0.052, "tab": 0.0176, "nl": 0.012, "zw": 0.020},
    },
    "heavy": {
        "pdf": {"hyph": 0.139, "sup": (2, 4), "space": 0.132, "numspace": 0.10},
        "ocr": {"conf": 0.15, "case": 0.078},
        "markup": {"wraps": (2, 3), "lone": (1, 2), "latex": (2, 3), "ent": (1, 3), "ent_extra": 0.05, "amp": 0.32},
        "enc": {"lig": 0.50, "moji": 0.18, "drop": 0.25},
        "norm": {"multi": 0.116, "nbsp": 0.117, "tab": 0.0355, "nl": 0.027, "zw": 0.0455},
    },
    "combined": {
        "pdf": {"hyph": 0.038, "sup": (1, 2), "space": 0.042, "numspace": 0.06},
        "ocr": {"conf": 0.035, "case": 0.030},
        "markup": {"wraps": (1, 2), "lone": (0, 1), "latex": (1, 2), "ent": (1, 1), "ent_extra": 0.27, "amp": 0.15},
        "enc": {"lig": 0.22, "moji": 0.10, "drop": 0.085},
        "norm": {"multi": 0.040, "nbsp": 0.038, "tab": 0.018, "nl": 0.015, "zw": 0.020},
    },
}

# English reference statistics measured on the existing clean statements.
F_EN = 0.19  # share of characters with an OCR confusion in OCR_GENERIC
LETTER_FRAC_EN = 0.756  # share of characters that are letters
CJK_BOUNDARY_FACTOR = 0.25  # per-character-boundary rate / per-word rate (0.4 eligible words, ~1.6 Han per word)
CJK_SPACING_FACTOR = 0.33  # letter-spaced spans per CJK character / P(lost space)
CJK_CHAR_WEIGHT = 2.5  # English characters of content per Han / kana / Hangul character

# --------------------------------------------------------------------------- scripts

UNSPACED = frozenset({"han", "kana"})
UNCASED = frozenset({"han", "kana", "hangul", "arabic", "hebrew"})


def script_of(c: str) -> str | None:
    o = ord(c)
    if o < 0x80:
        return "latin" if c.isalpha() else None
    if 0x4E00 <= o <= 0x9FFF or 0x3400 <= o <= 0x4DBF or 0xF900 <= o <= 0xFAFF or 0x20000 <= o <= 0x2FFFF or c in "々〆":
        return "han"
    if 0x3040 <= o <= 0x30FF or 0x31F0 <= o <= 0x31FF or 0xFF66 <= o <= 0xFF9F:
        return "kana"
    if 0xAC00 <= o <= 0xD7A3 or 0x1100 <= o <= 0x11FF or 0x3130 <= o <= 0x318F:
        return "hangul"
    if 0x0400 <= o <= 0x052F:
        return "cyrillic"
    if 0x0370 <= o <= 0x03FF or 0x1F00 <= o <= 0x1FFF:
        return "greek"
    if 0x0590 <= o <= 0x05FF:
        return "hebrew"
    if 0x0600 <= o <= 0x06FF or 0x0750 <= o <= 0x077F or 0xFB50 <= o <= 0xFDFF or 0xFE70 <= o <= 0xFEFC:
        return "arabic"
    if c.isalpha():
        return "latin" if unicodedata.name(c, "").startswith("LATIN") else "other"
    return None


def dominant_script(text: str) -> str:
    counts = Counter(s for s in map(script_of, text) if s)
    if not counts:
        return "latin"
    if counts["kana"]:  # Japanese: kana plus kanji
        counts["kana"] += counts.pop("han", 0)
    return max(sorted(counts), key=counts.__getitem__)


def text_language(text: str, lang: str | None) -> str:
    """ISO 639-1 code used to pick codecs; falls back to the script when unknown."""
    if lang:
        return lang.lower().split("-")[0]
    return {"kana": "ja", "han": "zh", "hangul": "ko", "cyrillic": "ru", "greek": "el",
            "arabic": "ar", "hebrew": "he"}.get(dominant_script(text), "en")


def _letter_runs(text: str) -> list[tuple[int, int, str]]:
    """(start, end, script) of maximal letter runs that share one script."""
    runs = []
    for m in re.finditer(r"[^\W\d_]+", text):
        start, cur = m.start(), None
        for i in range(m.start(), m.end()):
            sc = script_of(text[i]) or "other"
            if cur is None:
                cur, start = sc, i
            elif sc != cur:
                runs.append((start, i, cur))
                cur, start = sc, i
        runs.append((start, m.end(), cur))
    return runs


def _insert(text: str, edits: list[tuple[int, str]]) -> str:
    for pos, s in sorted(edits, key=lambda e: e[0], reverse=True):
        text = text[:pos] + s + text[pos:]
    return text


def _pick(rng: random.Random, options: str | tuple) -> str:
    """First option is the dominant misreading (about 85%), the rest share the remainder."""
    if len(options) == 1 or rng.random() < 0.85:
        return options[0]
    return rng.choice(options[1:])


# ---------------------------------------------------------------------- pdf_extraction
# Line-end hyphenation ("calcu-\nlations"), superscript footnote markers after a token,
# dropped spaces (more often next to digits: "ACT1106").
# Scripts: Hangul words break without a hyphen; Han/kana runs get bare line breaks between
# characters and letter-spaced spans ("国 家 自 然") instead of lost spaces, since they have
# no spaces to lose.

SUPERSCRIPTS = ("*", "†", "‡", "§", "¶", "1", "2", "3", "1,2", "2,3", "*,†")


def _pdf_extraction(text: str, rng: random.Random, p: dict, lang: str) -> str:
    edits = []
    for s, e, sc in _letter_runs(text):
        n = e - s
        if sc in UNSPACED:
            q = p["hyph"] * CJK_BOUNDARY_FACTOR
            edits += [(k, "\n") for k in range(s + 1, e) if rng.random() < q]
        elif sc == "hangul":
            if n >= 3 and rng.random() < p["hyph"]:
                edits.append((rng.randint(s + 1, e - 1), "\n"))
        elif n >= 6 and rng.random() < p["hyph"]:
            edits.append((rng.randint(s + 2, e - 2), "-\n"))
    text = _insert(text, edits)

    cands = {m.end() for m in re.finditer(r"\S(?=\s|$)", text)}
    cands |= {m.start() for m in re.finditer(r"(?<=\S)[，。；：、]", text)}
    cands = sorted(cands)
    n_sup = rng.randint(*p["sup"])
    if cands:
        picks = rng.sample(cands, min(n_sup, len(cands)))
        text = _insert(text, [(pos, rng.choice(SUPERSCRIPTS)) for pos in picks])

    out, n = [], len(text)
    for i, c in enumerate(text):
        if c == " ":
            q = p["space"]
            if (i > 0 and text[i - 1].isdigit()) or (i + 1 < n and text[i + 1].isdigit()):
                q += p["numspace"]
            if rng.random() < q:
                continue
        out.append(c)
    text = "".join(out)

    spans = []
    for s, e, sc in _letter_runs(text):
        if sc in UNSPACED and e - s >= 4 and rng.random() < min(1.0, p["space"] * CJK_SPACING_FACTOR * (e - s)):
            length = rng.randint(3, min(8, e - s))
            start = rng.randint(s, e - length)
            spans.append((start, start + length))
    for s, e in reversed(spans):
        text = text[:s] + " ".join(text[s:e]) + text[e:]
    return text


# -------------------------------------------------------------------------------- ocr
# Character and character-pair confusions, punctuation misreads, case flips.
# Scripts: Latin diacritics are misread as the bare or a different accent; Cyrillic and
# Greek get Latin homoglyphs and shape confusions (и/н, ш/щ, З/3); Han, kana, Hangul,
# Arabic and Hebrew get curated look-alike tables (未/末, カ/力, ㅐ/ㅔ vowel strokes, dot
# confusions); CJK full-width punctuation is misread as ASCII. Uncased scripts take the
# case-flip budget as extra confusions so a row does not go untouched; the per-candidate
# rate is scaled so the expected edits per character track English (capped, so a short
# confusion table is not hammered).

OCR_GENERIC = {
    "o": ("0",), "O": ("0",), "0": ("O",), "l": ("1",), "1": ("l", "L"), "I": ("l", "L"),
    "g": ("9",), "9": ("g",), "S": ("5",), "5": ("S",), "2": ("Z", "z"), "B": ("8",), "8": ("B",),
    ".": (",",), ",": (".",), "-": ("—",), ")": ("}",), "(": ("{",), "'": ("`",), ";": (":",),
    "，": (",", "、"), "。": (".", "o", "0"), "：": (":",), "；": (";",), "（": ("(",), "）": (")",),
    "、": ("，", ","), "「": ("[",), "」": ("]",), "【": ("[",), "】": ("]",),
}
OCR_MULTI = {"rn": "m", "ri": "n", "cl": "d", "nn": "rm"}

_CYR = {
    "а": "a", "е": "e", "о": "o0", "р": "p", "с": "c", "у": "y", "х": "x", "і": "i", "ї": "i",
    "А": "A", "В": "B8", "Е": "E", "К": "K", "М": "M", "Н": "H", "О": "O0", "Р": "P", "С": "C",
    "Т": "T", "Х": "X", "З": "3", "з": "3", "б": "6", "и": "н", "н": "и", "ш": "щ", "щ": "ш",
    "п": "л", "л": "п", "ё": "е", "й": "и", "ь": "ъ", "ъ": "ь", "Ш": "Щ", "Щ": "Ш",
}
_GREEK = {
    "α": "a", "ο": "o0", "ν": "v", "ρ": "p", "τ": "t", "υ": "u", "κ": "k", "ι": "i", "Α": "A", "Β": "B",
    "Ε": "E", "Ζ": "Z", "Η": "H", "Ι": "I", "Κ": "K", "Μ": "M", "Ν": "N", "Ο": "O0", "Ρ": "P",
    "Τ": "T", "Υ": "Y", "Χ": "X", "ά": "α", "έ": "ε", "ή": "η", "ί": "ι", "ό": "ο", "ύ": "υ", "ώ": "ω",
}
# Look-alike Han pairs, weighted toward funding-statement vocabulary.
_HAN_PAIRS = (
    "己已 已巳 未末 土士 日曰 人入 大太 天夫 千干 王玉 木本 刀力 白自 自目 目日 田由 甲申 贝见 今令 免兔 析折 "
    "持特 助肋 科料 项顶 顷项 金全 准淮 侯候 治冶 辨辩 盲肓 计什 市币 发友 委季 秀秃 浙淅 广厂 西酉 北比 津律 "
    "河何 福幅 建健 博傅 生牛 年午 会今 中申 校佼 部剖 编遍 号亏 资货 课裸 技枝 术朮 补捕 補捕 番審 財材 団困 "
    "振娠 興輿 術衛 援緩 若苦 費贅 盤般 第弟 研硏 院阮 所斤 省眷 题匙 支攴 业亚 东乐 江汪 海梅 京亰"
).split()
# Segmentation errors: a left/right character read as its two components.
_HAN_SPLITS = {
    "研": "石开", "科": "禾斗", "程": "禾呈", "和": "禾口", "助": "且力", "项": "工页", "明": "日月", "好": "女子",
    "林": "木木", "时": "日寸", "的": "白勺", "们": "亻门", "机": "木几", "院": "阝完", "部": "咅阝", "理": "王里",
    "现": "王见", "新": "亲斤", "版": "片反", "计": "讠十", "划": "戈刂", "地": "土也", "江": "氵工", "河": "氵可",
    "海": "氵每", "湖": "氵胡", "校": "木交", "技": "扌支", "持": "扌寺", "析": "木斤", "料": "米斗", "物": "牛勿",
    "特": "牛寺", "编": "纟扁", "结": "纟吉", "资": "次贝", "费": "弗贝", "题": "是页", "课": "讠果", "批": "扌比",
    "准": "冫隹", "号": "口丂", "機": "木幾", "構": "木冓", "財": "貝才", "振": "扌辰", "補": "衤甫",
    "課": "言果", "題": "是頁", "援": "扌爰", "費": "弗貝", "期": "其月", "野": "里予", "頼": "束頁", "職": "耳戠",
    "域": "土或", "动": "云力", "功": "工力", "加": "力口", "知": "矢口", "识": "讠只", "谢": "讠射",
}
_HAN: dict[str, tuple[str, ...]] = {}
for _pair in _HAN_PAIRS:
    _HAN[_pair[0]] = _HAN.get(_pair[0], ()) + (_pair[1],)
    _HAN[_pair[1]] = _HAN.get(_pair[1], ()) + (_pair[0],)
for _ch, _split in _HAN_SPLITS.items():
    _HAN[_ch] = tuple(dict.fromkeys(_HAN.get(_ch, ()) + (_split,)))
_KANA_PAIRS = (
    "カ力 エ工 ロ口 ニ二 ハ八 ー一 タ夕 ト卜 ヘへ ベべ ペぺ リり ソン シツ ッツ ャヤ ュユ ョヨ っつ ゃや ゅゆ ょよ "
    "ぱば パバ ぴび ピビ ぷぶ プブ ぽぼ ポボ ぬめ われ ねれ るろ はほ さき さち いり うら あお クケ ワウ フヲ スヌ チテ"
).split()
_KANA: dict[str, tuple[str, ...]] = {}
for _pair in _KANA_PAIRS:
    _KANA[_pair[0]] = _KANA.get(_pair[0], ()) + (_pair[1],)
    _KANA[_pair[1]] = _KANA.get(_pair[1], ()) + (_pair[0],)
_ARABIC = {"ب": "ت", "ت": "ث", "ث": "ت", "ج": "ح", "ح": "خ", "خ": "ح", "د": "ذ", "ذ": "د", "ر": "ز", "ز": "ر",
           "س": "ش", "ش": "س", "ص": "ض", "ض": "ص", "ط": "ظ", "ظ": "ط", "ع": "غ", "غ": "ع", "ف": "ق", "ق": "ف",
           "ن": "ت", "ي": "ى", "ى": "ي", "ة": "ه", "ه": "ة"}
_HEBREW = {"ה": "ח", "ח": "ה", "ו": "ז", "ז": "ו", "ן": "ו", "ב": "כ", "כ": "ב", "ד": "ר", "ר": "ד", "ם": "ס", "ס": "ם"}
SCRIPT_OCR = {"cyrillic": _CYR, "greek": _GREEK, "han": _HAN, "kana": _KANA, "arabic": _ARABIC, "hebrew": _HEBREW}
_ACCENTS = {"a": "áàâäã", "e": "éèêë", "i": "íìîï", "o": "óòôöõ", "u": "úùûü", "A": "ÁÀÂÄÃ", "E": "ÉÈÊË",
            "O": "ÓÒÔÖÕ", "U": "ÚÙÛÜ", "c": "ç", "n": "ñ", "C": "Ç", "N": "Ñ"}
# Hangul medial vowels that differ by one short stroke: ㅏ/ㅑ ㅐ/ㅔ ㅒ/ㅖ ㅓ/ㅕ ㅗ/ㅛ ㅜ/ㅠ
_HANGUL_VOWEL_SWAP = {0: 2, 2: 0, 1: 5, 5: 1, 3: 7, 7: 3, 4: 6, 6: 4, 8: 12, 12: 8, 13: 17, 17: 13}


def _base_letter(c: str) -> str | None:
    d = unicodedata.normalize("NFD", c)
    if len(d) > 1 and all(unicodedata.combining(x) for x in d[1:]):
        return d[0]
    return None


def _ocr_options(c: str) -> tuple[str | None, tuple | str | None]:
    """(script bucket, misreadings) for a character outside OCR_GENERIC."""
    sc = script_of(c)
    if sc in SCRIPT_OCR:
        return sc, SCRIPT_OCR[sc].get(c)
    if sc == "hangul" and 0xAC00 <= ord(c) <= 0xD7A3:
        idx = ord(c) - 0xAC00
        lead, vowel, tail = idx // 588, (idx % 588) // 28, idx % 28
        opts = []
        if vowel in _HANGUL_VOWEL_SWAP:
            opts.append(chr(0xAC00 + lead * 588 + _HANGUL_VOWEL_SWAP[vowel] * 28 + tail))
        if tail:
            opts.append(chr(0xAC00 + lead * 588 + vowel * 28))
        return "hangul", tuple(opts) or None
    if 0xFF01 <= ord(c) <= 0xFF5E:  # full-width ASCII: misread as its generic confusion
        opts = OCR_GENERIC.get(chr(ord(c) - 0xFEE0))
        return None, tuple(chr(ord(o) + 0xFEE0) if 0x21 <= ord(o) <= 0x7E else o for o in opts) if opts else None
    if sc == "latin":
        base = _base_letter(c)
        if base and base in _ACCENTS:
            alts = [a for a in _ACCENTS[base] if a != c]
            return None, (base, *alts)
    return None, None


def _ocr(text: str, rng: random.Random, p: dict, lang: str) -> str:
    conf, case = p["conf"], p["case"]
    text = re.sub("rn|ri|cl|nn", lambda m: OCR_MULTI[m.group(0)] if rng.random() < conf * 1.8 else m.group(0), text)

    n_script, n_cand = Counter(), Counter()
    for c in text:
        if c in OCR_GENERIC:
            continue
        sc = script_of(c)
        if sc and sc != "latin":
            n_script[sc] += 1
            if _ocr_options(c)[1]:
                n_cand[sc] += 1
    rate = {}
    for sc in sorted(n_cand):
        target = conf * F_EN + (case * LETTER_FRAC_EN if sc in UNCASED else 0.0)
        if sc in ("han", "kana", "hangul"):
            target *= CJK_CHAR_WEIGHT
        rate[sc] = min(4 * conf, 0.35, target * n_script[sc] / n_cand[sc])

    out = []
    for c in text:
        opts, q = OCR_GENERIC.get(c), conf
        if opts is None:
            bucket, opts = _ocr_options(c)
            q = rate.get(bucket, conf)
        if opts and rng.random() < q:
            c = _pick(rng, opts)
        out.append(c)

    flipped = []
    for c in out:
        if c.isalpha() and c.lower() != c.upper():
            s = c.swapcase()
            if len(s) == 1 and rng.random() < case:
                c = s
        flipped.append(c)
    return "".join(flipped)


# --------------------------------------------------------------------- markup_residue
# Tags wrapped around a token (or a 2-4 character span inside a long CJK token), lone
# opening/closing tags, LaTeX wrappers and $...$, HTML entities (&#160; for a space,
# named/numeric entities for quotes, dashes and &), sometimes escaped again (&amp;#160;).
# Scripts: non-ASCII letters may become numeric character references (&#22269;), and text
# without spaces gets those instead of &#160;.

TAGS = ("p", "bold", "sup", "sub", "ext-link", "span", "xref", "italic", "jats:award-id", "jats:funding-source")
LATEX = ("\\href{url}{", "\\text{", "\\mbox{", "\\textbf{", "\\emph{", "\\textit{")
CHAR_ENTITIES = {"'": ("&#x27;", "&apos;"), '"': ("&quot;",), "—": ("&#x2014;",), "–": ("&#x2013;",),
                 "&": ("&amp;",), "<": ("&lt;",), ">": ("&gt;",)}
ENTITY_RE = re.compile(r"&(?:amp;)*(?:#\d+|#x[0-9A-Fa-f]+|[a-z]+);")
MARKUP_RE = re.compile(r"</?[A-Za-z][\w:-]*>|&(?:amp;)*(?:#\d+|#x[0-9A-Fa-f]+|[a-z]+);|\\[A-Za-z]+\{(?:url\}\{)?")
NCR_P = {"en": 0.0, "latin": 0.15, "other": 0.35}  # P(numeric char ref instead of &#160;)


def _token_spans(text: str, rng: random.Random) -> list[tuple[int, int]]:
    """Whitespace tokens; inside a long unspaced CJK token, a few 2-4 character spans of CJK
    letters (never overlapping markup inserted earlier, which is ASCII)."""
    spans = []
    for m in re.finditer(r"\S+", text):
        s, e = m.span()
        runs = [(a, b) for a, b, sc in _letter_runs(text[s:e]) if sc in UNSPACED or sc == "hangul"]
        n_cjk = sum(b - a for a, b in runs)
        if e - s > 8 and n_cjk > 8:
            for _ in range(max(1, n_cjk // 12)):
                a, b = rng.choice([r for r in runs if r[1] - r[0] >= 2] or runs)
                length = min(b - a, rng.randint(2, 4))
                start = rng.randint(a, b - length)
                spans.append((s + start, s + start + length))
        else:
            spans.append((s, e))
    return sorted(set(spans))


def _markup_residue(text: str, rng: random.Random, p: dict, lang: str) -> str:
    p_ncr = NCR_P["en"] if lang == "en" else NCR_P["latin" if dominant_script(text) == "latin" else "other"]
    n_ent = rng.randint(*p["ent"]) + (rng.random() < p["ent_extra"])
    for _ in range(n_ent):
        inside = {i for m in ENTITY_RE.finditer(text) for i in range(*m.span())}
        chars = [i for i, c in enumerate(text) if c in CHAR_ENTITIES and i not in inside]
        spaces = [i for i, c in enumerate(text) if c == " "]
        ncr = [i for i, c in enumerate(text) if ord(c) > 127 and c.isalpha()]
        if chars and rng.random() < 0.55:
            i = rng.choice(chars)
            ent = rng.choice(CHAR_ENTITIES[text[i]])
        elif ncr and (not spaces or rng.random() < p_ncr):
            i = rng.choice(ncr)
            ent = f"&#{ord(text[i])};" if rng.random() < 0.6 else f"&#x{ord(text[i]):X};"
        elif spaces:
            i = rng.choice(spaces)
            ent = "&#160;"
        else:
            continue
        if rng.random() < p["amp"]:  # escaped again: &amp;#160;, sometimes &amp;amp;#160;
            ent = "&amp;" + ent[1:]
            while rng.random() < 0.13:
                ent = "&amp;" + ent[1:]
        text = text[:i] + ent + text[i + 1:]

    for _ in range(rng.randint(*p["wraps"])):
        spans = _token_spans(text, rng)
        if not spans:
            break
        s, e = rng.choice(spans)
        tag = rng.choice(TAGS)
        text = f"{text[:s]}<{tag}>{text[s:e]}</{tag}>{text[e:]}"
    for _ in range(rng.randint(*p["lone"])):
        spans = _token_spans(text, rng)
        if not spans:
            break
        s, e = rng.choice(spans)
        tag = rng.choice(TAGS)
        text = f"{text[:s]}<{tag}>{text[s:]}" if rng.random() < 0.5 else f"{text[:e]}</{tag}>{text[e:]}"
    for _ in range(rng.randint(*p["latex"])):
        spans = _token_spans(text, rng)
        if not spans:
            break
        s, e = rng.choice(spans)
        k = rng.randrange(len(LATEX) + 1)
        left, right = ("$", "$") if k == len(LATEX) else (LATEX[k], "}")
        text = f"{text[:s]}{left}{text[s:e]}{right}{text[e:]}"
    return text


# --------------------------------------------------------------------------- encoding
# Ligatures (fi -> U+FB01), UTF-8 read as Latin-1 / cp1252 per non-ASCII character
# (é -> Ã©, ’ -> â€™ or â\x80\x99), occasionally twice, and dropped diacritics.
# Scripts (character-level mojibake would shred them, so it works on words or spans):
#   Cyrillic / Greek / Arabic / Hebrew: a whole word mis-decoded (UTF-8 as cp1251 "РѕСЃ",
#     as Latin-1 "Ð¾Ñ", or the legacy code page read as cp1252 "Ðîññèÿ", KOI8-R as cp1251);
#     lost marks: ё->е, й->и, Greek tonos, Arabic harakat, Hebrew niqqud.
#   Han / kana / Hangul: a 2-6 character span mis-decoded (UTF-8 as GBK / cp932 / cp949 or
#     Latin-1, or the legacy code page read as UTF-8 giving U+FFFD); ASCII tokens switched to
#     full-width forms or full-width runs to ASCII, katakana runs to half-width; Japanese
#     dakuten lost or split off (が -> か / か゛); Hangul words decomposed to conjoining jamo (NFD).

LIGATURES = {"ffi": "ﬃ", "ffl": "ﬄ", "ff": "ﬀ", "fi": "ﬁ", "fl": "ﬂ"}
LEGACY = {"cyrillic": "cp1251", "greek": "cp1253", "arabic": "cp1256", "hebrew": "cp1255"}
CJK_CODEC = {"zh": "gbk", "ja": "cp932", "ko": "cp949"}


def _sloppy_decode(data: bytes, codec: str) -> str:
    """Single-byte decode that maps undefined bytes to the same code point (as browsers do)."""
    out = []
    for b in data:
        try:
            out.append(bytes([b]).decode(codec))
        except UnicodeDecodeError:
            out.append(chr(b))
    return "".join(out)


def mojibake(s: str, encode_as: str = "utf-8", decode_as: str = "latin-1") -> str:
    data = s.encode(encode_as, errors="replace")
    if decode_as in ("latin-1", "cp1252", "cp1251", "cp1253", "cp1255", "cp1256", "koi8-r"):
        return _sloppy_decode(data, decode_as)
    return data.decode(decode_as, errors="replace")


def _latin_moji(c: str, rng: random.Random) -> str:
    out = mojibake(c, "utf-8", rng.choice(("latin-1", "cp1252")))
    if rng.random() < 0.12:  # mojibake of the mojibake: â€™ -> Ã¢â‚¬â„¢ style
        k = rng.randrange(len(out))
        if ord(out[k]) > 127:
            out = out[:k] + mojibake(out[k], "utf-8", "latin-1") + out[k + 1:]
    return out


def _to_fullwidth(s: str) -> str:
    return "".join(chr(ord(c) + 0xFEE0) if 0x21 <= ord(c) <= 0x7E else ("\u3000" if c == " " else c) for c in s)


def _to_halfwidth(s: str) -> str:
    return "".join(chr(ord(c) - 0xFEE0) if 0xFF01 <= ord(c) <= 0xFF5E else c for c in s)


def _cjk_span_moji(span: str, sc: str, lang: str, rng: random.Random) -> str:
    codec = CJK_CODEC.get(lang) or {"kana": "cp932", "hangul": "cp949"}.get(sc, "gbk")
    mode = rng.random()
    if mode < 0.5:
        return mojibake(span, "utf-8", codec)
    if mode < 0.8:
        return mojibake(span, "utf-8", rng.choice(("latin-1", "cp1252")))
    return mojibake(span, codec, "utf-8")


def _encoding(text: str, rng: random.Random, p: dict, lang: str) -> str:
    text = re.sub("ffi|ffl|ff|fi|fl", lambda m: LIGATURES[m.group(0)] if rng.random() < p["lig"] else m.group(0), text)
    dom = dominant_script(text)
    cjk_text = dom in ("han", "kana", "hangul")

    # whole-word / span mojibake for non-Latin scripts
    pieces, last = [], 0
    for s, e, sc in _letter_runs(text):
        if sc in LEGACY and rng.random() < p["moji"] * 0.5:
            legacy = LEGACY[sc]
            how = rng.random()
            if how < 0.45:
                new = mojibake(text[s:e], "utf-8", legacy)
            elif how < 0.75:
                new = mojibake(text[s:e], "utf-8", rng.choice(("latin-1", "cp1252")))
            elif sc == "cyrillic" and how < 0.85:
                new = mojibake(text[s:e], "koi8-r", "cp1251")
            else:
                new = mojibake(text[s:e], legacy, "cp1252")
            pieces += [text[last:s], new]
            last = e
        elif sc in ("han", "kana", "hangul"):
            n_spans = sum(rng.random() < p["moji"] for _ in range((e - s) // 8 + 1))
            if n_spans:
                length = min(e - s, rng.randint(2, 6))
                a = rng.randint(s, e - length)
                pieces += [text[last:a], _cjk_span_moji(text[a:a + length], sc, lang, rng)]
                last = a + length
    text = "".join(pieces) + text[last:]

    if cjk_text:
        # ASCII tokens embedded in CJK text (IDs, acronyms), never inside markup residue
        protected = [m.span() for m in MARKUP_RE.finditer(text)]

        def width(m: re.Match) -> str:
            if any(a < m.end() and m.start() < b for a, b in protected) or rng.random() >= p["moji"] * 1.5:
                return m.group(0)
            return _to_fullwidth(m.group(0)) if m.group(0).isascii() else _to_halfwidth(m.group(0))
        text = re.sub(r"(?<![A-Za-z0-9_])[A-Za-z0-9][A-Za-z0-9.\-/()]*|[\uff01-\uff5e]+", width, text)
        if lang == "ja" or dom == "kana":
            text = re.sub(r"[ァ-ヺー]{2,}", lambda m: m.group(0).translate(_HALF_KATAKANA)
                          if rng.random() < p["moji"] * 2 else m.group(0), text)

    out = []
    for c in text:
        o, sc = ord(c), script_of(c)
        base = _base_letter(c)
        if o < 0x80:
            out.append(c)
        elif sc == "cyrillic" or sc == "greek":
            # ё->е, й->и, Greek tonos: the marks a lossy pipeline strips
            out.append(base if base and (sc == "greek" or c in "ёйЁЙ") and rng.random() < p["drop"] else c)
        elif sc == "kana":
            if base and rng.random() < p["drop"]:  # dakuten lost, or split off as a spacing mark
                mark = unicodedata.normalize("NFD", c)[1]
                c = base if rng.random() < 0.7 else base + ("゛" if mark == "゙" else "゜")
            out.append(c)
        elif 0x0591 <= o <= 0x0670 and unicodedata.combining(c):
            if rng.random() >= p["drop"] * 3:  # Arabic harakat / Hebrew niqqud
                out.append(c)
        elif sc == "latin" or (sc is None and (o < 0x2E80 or 0xFB00 <= o <= 0xFB06)):
            # Latin letters with diacritics, typographic punctuation, NBSP, ligatures
            if base and rng.random() < p["drop"]:
                out.append(base)
            elif rng.random() < p["moji"]:
                out.append(_latin_moji(c, rng))
            else:
                out.append(c)
        else:
            out.append(c)
    text = "".join(out)

    if dom == "hangul":
        text = re.sub(r"[\uac00-\ud7a3]+", lambda m: unicodedata.normalize("NFD", m.group(0)) if rng.random() < p["drop"] else m.group(0), text)
    return text


_HALF_KATAKANA = str.maketrans({
    "ァ": "ｧ", "ア": "ｱ", "ィ": "ｨ", "イ": "ｲ", "ゥ": "ｩ", "ウ": "ｳ", "ェ": "ｪ", "エ": "ｴ", "ォ": "ｫ", "オ": "ｵ",
    "カ": "ｶ", "キ": "ｷ", "ク": "ｸ", "ケ": "ｹ", "コ": "ｺ", "サ": "ｻ", "シ": "ｼ", "ス": "ｽ", "セ": "ｾ", "ソ": "ｿ",
    "タ": "ﾀ", "チ": "ﾁ", "ッ": "ｯ", "ツ": "ﾂ", "テ": "ﾃ", "ト": "ﾄ", "ナ": "ﾅ", "ニ": "ﾆ", "ヌ": "ﾇ", "ネ": "ﾈ",
    "ノ": "ﾉ", "ハ": "ﾊ", "ヒ": "ﾋ", "フ": "ﾌ", "ヘ": "ﾍ", "ホ": "ﾎ", "マ": "ﾏ", "ミ": "ﾐ", "ム": "ﾑ", "メ": "ﾒ",
    "モ": "ﾓ", "ャ": "ｬ", "ヤ": "ﾔ", "ュ": "ｭ", "ユ": "ﾕ", "ョ": "ｮ", "ヨ": "ﾖ", "ラ": "ﾗ", "リ": "ﾘ", "ル": "ﾙ",
    "レ": "ﾚ", "ロ": "ﾛ", "ワ": "ﾜ", "ヲ": "ｦ", "ン": "ﾝ", "ー": "ｰ",
    "ガ": "ｶﾞ", "ギ": "ｷﾞ", "グ": "ｸﾞ", "ゲ": "ｹﾞ", "ゴ": "ｺﾞ", "ザ": "ｻﾞ", "ジ": "ｼﾞ", "ズ": "ｽﾞ", "ゼ": "ｾﾞ",
    "ゾ": "ｿﾞ", "ダ": "ﾀﾞ", "ヂ": "ﾁﾞ", "ヅ": "ﾂﾞ", "デ": "ﾃﾞ", "ド": "ﾄﾞ", "バ": "ﾊﾞ", "ビ": "ﾋﾞ", "ブ": "ﾌﾞ",
    "ベ": "ﾍﾞ", "ボ": "ﾎﾞ", "パ": "ﾊﾟ", "ピ": "ﾋﾟ", "プ": "ﾌﾟ", "ペ": "ﾍﾟ", "ポ": "ﾎﾟ", "ヴ": "ｳﾞ",
})


# ---------------------------------------------------------------------- normalization
# Runs of extra spaces, spaces turned into NBSP / tab / newline, zero-width characters
# (U+200B/200C/200D/FEFF) inserted anywhere. Scripts: Han/kana text has few spaces, so
# character boundaries inside those runs get stray ideographic spaces, spaces, NBSPs and
# newlines at a correspondingly lower rate.

ZERO_WIDTH = ("\u200b", "\u200c", "\u200d", "\ufeff")


def _normalization(text: str, rng: random.Random, p: dict, lang: str) -> str:
    text = re.sub(" ", lambda m: " " * rng.randint(2, 4) if rng.random() < p["multi"] else " ", text)

    def space(m: re.Match) -> str:
        r = rng.random()
        if r < p["nbsp"]:
            return "\xa0"
        if r < p["nbsp"] + p["tab"]:
            return "\t"
        if r < p["nbsp"] + p["tab"] + p["nl"]:
            return "\n"
        return " "
    text = re.sub(" ", space, text)

    q = (p["multi"] + p["nbsp"] + p["tab"] + p["nl"]) * CJK_BOUNDARY_FACTOR
    edits = []
    for s, e, sc in _letter_runs(text):
        if sc in UNSPACED:
            edits += [(k, rng.choice(("\u3000", " ", "  ", "\xa0", "\n"))) for k in range(s + 1, e) if rng.random() < q]
    text = _insert(text, edits)

    out = []
    for c in text:
        weight = CJK_CHAR_WEIGHT if script_of(c) in ("han", "kana", "hangul") else 1.0
        if rng.random() < p["zw"] * weight:
            out.append(rng.choice(ZERO_WIDTH))
        out.append(c)
    return "".join(out)


FAMILY_FUNCS = {
    "pdf_extraction": ("pdf", _pdf_extraction),
    "ocr": ("ocr", _ocr),
    "markup_residue": ("markup", _markup_residue),
    "encoding": ("enc", _encoding),
    "normalization": ("norm", _normalization),
}


# ---------------------------------------------------------------------------- degrade

def derive_seed(*parts) -> int:
    """Deterministic 32-bit seed (the existing rows carry 32-bit seeds)."""
    return int.from_bytes(hashlib.sha256("\x1f".join(map(str, parts)).encode()).digest()[:4], "big")


def sample_plan(seed: int) -> tuple[str, list[str]]:
    rng = random.Random(seed)
    tier = rng.choice(TIERS)
    k = rng.randint(*TIER_FAMILY_COUNTS[tier])
    return tier, sorted(rng.sample(FAMILIES, k), key=FAMILIES.index)


def _apply(text: str, tier: str, families: list[str], seed: int, lang: str) -> str:
    for fam in FAMILIES:
        if fam in families:
            key, func = FAMILY_FUNCS[fam]
            text = func(text, random.Random(f"{seed}:{fam}"), PARAMS[tier][key], lang)
    return text


def degrade(text: str, tier: str, families: list[str], seed: int, lang: str | None = None,
            ensure_change: bool = True) -> str:
    """Apply `families` at `tier` to `text`; deterministic in (text, tier, families, seed, lang).

    With ensure_change, a result identical to the input (possible for short ASCII text under
    ocr/encoding alone) is retried with derived seeds, then forced with a minimal edit.
    """
    lang = text_language(text, lang)
    out = _apply(text, tier, families, seed, lang)
    attempt = 1
    while ensure_change and out == text and attempt <= 3:
        out = _apply(text, tier, families, derive_seed(seed, "retry", attempt), lang)
        attempt += 1
    if ensure_change and out == text:
        out = _force_change(text, families, random.Random(f"{seed}:force"))
    return out


def _force_change(text: str, families: list[str], rng: random.Random) -> str:
    if "ocr" in families:
        idx = [i for i, c in enumerate(text) if c in OCR_GENERIC or (c.isalpha() and len(c.swapcase()) == 1 and c.swapcase() != c)]
        if idx:
            i = rng.choice(idx)
            c = text[i]
            new = _pick(rng, OCR_GENERIC[c]) if c in OCR_GENERIC else c.swapcase()
            return text[:i] + new + text[i + 1:]
    if "encoding" in families:
        m = re.search("ffi|ffl|ff|fi|fl", text)
        if m:
            return text[:m.start()] + LIGATURES[m.group(0)] + text[m.end():]
        idx = [i for i, c in enumerate(text) if ord(c) > 127 and not c.isspace()]
        if idx:
            i = rng.choice(idx)
            return text[:i] + mojibake(text[i], "utf-8", "latin-1") + text[i + 1:]
        return mojibake("\ufeff", "utf-8", "latin-1") + text  # UTF-8 BOM read as Latin-1: ï»¿
    i = rng.randint(0, len(text))
    return text[:i] + rng.choice(ZERO_WIDTH) + text[i:]


def make_degraded(text: str, seed: int, lang: str | None = None) -> tuple[str, dict]:
    """Sample a plan from `seed`, degrade, and return (text, augmentation)."""
    tier, families = sample_plan(seed)
    return degrade(text, tier, families, seed, lang), {"tier": tier, "degradations_applied": families, "seed": seed}


# ----------------------------------------------------------------------- with_context
# Existing layout: full_text = before + sep + statement + sep + after, with sep drawn from
# the weights below (independently on each side), each side optionally empty, markdown
# "## Heading" lines in about 15% of before-texts. Here before/after are the paper's real
# neighbouring paragraphs (nearest first), cut at paragraph or sentence boundaries toward
# per-side target lengths drawn from the existing with-context rows; a language-appropriate
# "## Acknowledgments"-style heading goes right before the statement in HEADING_P of rows.

CONTEXT_SEPARATORS = (("\n\n", 3), ("\n", 2), ("\n \n", 1), ("  ", 1), (" ", 1), ("\r\n\r\n", 1), ("\n\n\n", 1))
CONTEXT_SCALE = {"han": 0.35, "kana": 0.35, "hangul": 0.5}  # chars of context per English char
HEADING_P = 0.12
HEADINGS = {
    "en": ("Acknowledgments", "Acknowledgements", "Funding", "Funding information", "Acknowledgments and funding"),
    "zh": ("致谢", "基金项目", "资助信息"), "ja": ("謝辞", "研究資金", "助成"), "ko": ("사사", "감사의 글", "연구비 지원"),
    "ru": ("Благодарности", "Финансирование", "Источник финансирования"), "uk": ("Подяки", "Фінансування"),
    "es": ("Agradecimientos", "Financiación", "Financiamiento"), "pt": ("Agradecimentos", "Financiamento", "Apoio financeiro"),
    "de": ("Danksagung", "Förderung", "Finanzierung"), "fr": ("Remerciements", "Financement"),
    "it": ("Ringraziamenti", "Finanziamento"), "pl": ("Podziękowania", "Finansowanie"), "nl": ("Dankwoord", "Financiering"),
    "tr": ("Teşekkür", "Finansman"), "cs": ("Poděkování", "Financování"), "id": ("Ucapan terima kasih", "Pendanaan"),
    "ar": ("شكر وتقدير", "التمويل"), "fa": ("سپاسگزاری", "حمایت مالی"),
}
# Paragraphs that acknowledge funding themselves. Real neighbours matching this are dropped so
# the with-context row carries no funder the gold label lacks.
FUNDING_STRONG_RE = re.compile(
    r"(?i)supported (?:in part |partly |partially |financially )?by|funded by|funding (?:from|by|was provided)"
    r"|grant (?:no|number|agreement)|financial(?:ly)? support|under (?:grant|award|contract)|award (?:no|number)"
    r"|资助|基金项目|项目编号|批准号|助成|補助金|科研費|支援を受け|지원을 받|지원으로|연구비"
    r"|при (?:финансовой )?поддержке|финансов\w* поддержк|грант|финансир|financiad|financiamento|subvenci|apoio financeiro"
    r"|gefördert|förderkennzeichen|financé|soutien financier|finanziat|sfinansowan|tarafından desteklen"
)
# Donor paragraphs (borrowed from another paper) must not mention funding at all.
FUNDING_ANY_RE = re.compile(
    FUNDING_STRONG_RE.pattern + r"|\b(?:fund(?:ed|ing|s)?|grants?|sponsor\w*|fellowship|scholarship|funders?)\b"
    r"|基金|资助|項目|助成|補助|研究費|재단|지원|фонд|финанс|financ|beca\b|bolsa|auxílio|förder|stipend|sovvenzion"
    r"|dofinans|destek|تمويل|منحة"
)
_SENT_END_RE = re.compile(r"(?<=[.!?])\s+(?=\S)|(?<=[。！？])")


def separator(rng: random.Random) -> str:
    return rng.choices([s for s, _ in CONTEXT_SEPARATORS], weights=[w for _, w in CONTEXT_SEPARATORS])[0]


def paragraphs(ctx) -> list[str]:
    if not ctx:
        return []
    items = ctx if isinstance(ctx, list) else [ctx]
    out = []
    for item in items:
        if not isinstance(item, str):
            continue
        parts = re.split(r"\n\s*\n", item) if re.search(r"\n\s*\n", item) else item.split("\n")
        out += [p.strip() for p in parts if p.strip()]
    return out


def usable_paragraph(p: str, statement: str, strict_re: re.Pattern) -> bool:
    cjk = sum(script_of(c) in ("han", "kana", "hangul") for c in p)
    if len(p) < (8 if cjk > len(p) / 3 else 15):
        return False
    if statement in p or p in statement:
        return False
    if sum(c.isalpha() for c in p) < 0.3 * len(p):
        return False
    return not strict_re.search(p)


def _sentence_starts(p: str) -> list[int]:
    return [0] + [m.end() for m in _SENT_END_RE.finditer(p) if 0 < m.end() < len(p)]


def take_tail(paras: list[str], target: int) -> list[str]:
    """Paragraphs nearest the statement (end of `paras`) up to about `target` characters."""
    if target <= 0:
        return []
    out, total = [], 0
    for p in reversed(paras):
        room = target - total
        if out and room < 0.1 * target:
            break
        if len(p) <= room * 1.15:
            out.insert(0, p)
            total += len(p) + 2
            continue
        fits = [s for s in _sentence_starts(p) if len(p) - s <= room * 1.15]
        if fits:
            out.insert(0, p[min(fits):])
        elif not out:
            cut = len(p) - room
            nxt = re.search(r"\s", p[cut:]) if script_of(p[cut]) not in UNSPACED else None
            out.insert(0, p[cut + nxt.end():] if nxt and nxt.end() < room // 2 else p[cut:])
        break
    return out


def take_head(paras: list[str], target: int) -> list[str]:
    """Paragraphs nearest the statement (start of `paras`) up to about `target` characters."""
    if target <= 0:
        return []
    out, total = [], 0
    for p in paras:
        room = target - total
        if out and room < 0.1 * target:
            break
        if len(p) <= room * 1.15:
            out.append(p)
            total += len(p) + 2
            continue
        ends = [s for s in _sentence_starts(p)[1:] + [len(p)] if s <= room * 1.15]
        if ends:
            out.append(p[:max(ends)].rstrip())
        elif not out:
            cut = room
            prev = p.rfind(" ", 0, cut) if script_of(p[cut - 1]) not in UNSPACED else -1
            out.append(p[:prev] if prev > room // 2 else p[:cut])
        break
    return out


def usable_context(statement: str, before, after) -> tuple[list[str], list[str], int]:
    """Usable neighbouring paragraphs on each side and how many were dropped."""
    raw_b, raw_a = paragraphs(before), paragraphs(after)
    pb = [p for p in raw_b if usable_paragraph(p, statement, FUNDING_STRONG_RE)]
    pa = [p for p in raw_a if usable_paragraph(p, statement, FUNDING_STRONG_RE)]
    return pb, pa, len(raw_b) + len(raw_a) - len(pb) - len(pa)


def empty_side_probability(existing_empty: float, unavailable: float) -> float:
    """P(blank an available side) so that blank sides overall match the existing share."""
    return max(0.0, existing_empty - unavailable) / max(1e-9, 1.0 - unavailable)


def build_with_context(statement: str, before, after, rng: random.Random, lang: str | None,
                       ref_lengths: list[tuple[int, int]], donor=None, empty_p: tuple[float, float] = (0.0, 0.0)) -> dict:
    """Embed `statement` byte-identically between trimmed real context.

    Target lengths per side are drawn from the non-empty sides of the existing rows (scaled for
    CJK); an available side is left empty with probability empty_p (see empty_side_probability),
    but never both. `donor` is a callable returning (before_paras, after_paras) borrowed from
    another paper of the same source and language, used only when this paper has no usable
    neighbours. Returns before, after, full_text and bookkeeping.
    """
    pb, pa, dropped = usable_context(statement, before, after)
    source = "real"
    if not pb and not pa and donor is not None:
        pb, pa = donor()
        source = "donor" if (pb or pa) else "none"
    elif not pb and not pa:
        source = "none"

    scale = CONTEXT_SCALE.get(dominant_script(statement), 1.0)
    ref_b = [b for b, _ in ref_lengths if b]
    ref_a = [a for _, a in ref_lengths if a]
    tb = int(rng.choice(ref_b) * scale) if pb and rng.random() >= empty_p[0] else 0
    ta = int(rng.choice(ref_a) * scale) if pa and rng.random() >= empty_p[1] else 0
    if not tb and not ta and (pb or pa):
        tb, ta = (int(rng.choice(ref_b) * scale), 0) if pb else (0, int(rng.choice(ref_a) * scale))
    before_txt = (rng.choice(("\n\n", "\n\n", "\n"))).join(take_tail(pb, tb))
    after_txt = (rng.choice(("\n\n", "\n\n", "\n"))).join(take_head(pa, ta))
    achieved = (len(before_txt), len(after_txt))

    sep_b, sep_a = separator(rng), separator(rng)
    if source != "none" and rng.random() < HEADING_P:
        code = (lang or "en").lower().split("-")[0]
        heading = rng.choice(HEADINGS.get(code, HEADINGS["en"]))
        before_txt = (before_txt + "\n\n" if before_txt else "") + "## " + heading
        sep_b = rng.choice(("\n", "\n\n"))
    full = (before_txt + sep_b if before_txt else "") + statement + (sep_a + after_txt if after_txt else "")
    assert statement in full
    avail = (sum(map(len, pb)) + 2 * max(0, len(pb) - 1), sum(map(len, pa)) + 2 * max(0, len(pa) - 1))
    return {"before": before_txt, "after": after_txt, "full_text": full, "context_source": source,
            "dropped_paragraphs": dropped, "target": (tb, ta), "available": avail, "achieved": achieved}


# -------------------------------------------------------------------------- metrics

def levenshtein(a: str, b: str) -> int:
    """Bit-parallel (Myers / Hyyrö) edit distance."""
    if len(a) < len(b):
        a, b = b, a
    m = len(b)
    if m == 0:
        return len(a)
    peq: dict[str, int] = {}
    for i, c in enumerate(b):
        peq[c] = peq.get(c, 0) | (1 << i)
    full, pv, mv, score, top = (1 << m) - 1, (1 << m) - 1, 0, m, 1 << (m - 1)
    for c in a:
        eq = peq.get(c, 0)
        xv = eq | mv
        xh = (((eq & pv) + pv) ^ pv) | eq
        ph = mv | (~(xh | pv) & full)
        mh = pv & xh
        if ph & top:
            score += 1
        elif mh & top:
            score -= 1
        ph = ((ph << 1) | 1) & full
        mh = (mh << 1) & full
        pv = mh | (~(xv | ph) & full)
        mv = ph & xv
    return score


_TAG_RE = re.compile(r"</?(p|bold|sup|sub|ext-link|span|xref|italic|jats:award-id|jats:funding-source)>")
_ENT_RE = ENTITY_RE
_MOJI_RE = re.compile(r"[\u00c2-\u00c5][\u0080-\u00bf]|\u00e2[\u0080-\u00bf\u0152\u0153\u0160\u0161\u0178\u017d\u017e\u0192\u02c6\u02dc\u2013-\u2122]|\u00ef\u00bb\u00bf|\u00ef\u00ac.|\ufffd")
METRICS = ("ned", "len_ratio", "tags", "tags_unpaired", "latex", "dollar", "entities", "ent_160", "ent_amp",
           "zero_width", "nbsp", "multi_space", "tabs", "newlines", "hyph_breaks", "superscripts", "lost_spaces",
           "digit_letter_swaps", "case_flips", "mojibake", "ligatures", "diacritics_lost")
PER_100W = {"zero_width", "nbsp", "multi_space", "tabs", "newlines", "hyph_breaks", "lost_spaces",
            "digit_letter_swaps", "case_flips"}


def _cnt(pattern: str | re.Pattern, s: str) -> int:
    return len(re.findall(pattern, s))


def artifact_metrics(src: str, deg: str) -> dict:
    """Artifact counts of `deg` relative to `src` (differences, so natural text cancels out)."""
    words = max(1, len(src.split())) / 100
    tags = _TAG_RE.findall(deg)
    opens = _cnt(r"<(?:p|bold|sup|sub|ext-link|span|xref|italic|jats:award-id|jats:funding-source)>", deg)
    closes = len(tags) - opens
    ents = _ENT_RE.findall(deg)
    stripped = re.sub(r"&(?:amp;)*#160;", " ", deg).replace("-\n", "").replace("—\n", "")
    stripped = re.sub("[\u200b\u200c\u200d\ufeff]", "", stripped)
    stripped = re.sub(_TAG_RE, "", stripped)
    m = {
        "ned": levenshtein(src, deg) / max(1, len(src), len(deg)),
        "len_ratio": len(deg) / max(1, len(src)),
        "tags": len(tags),
        "tags_unpaired": abs(opens - closes),
        "latex": _cnt(r"\\(?:href|text|mbox|textbf|emph|textit)\{", deg) - _cnt(r"\\(?:href|text|mbox|textbf|emph|textit)\{", src),
        "dollar": (deg.count("$") - src.count("$")) // 2,
        "entities": len(ents) - len(_ENT_RE.findall(src)),
        "ent_160": sum(e.endswith("#160;") for e in ents),
        "ent_amp": sum(e.startswith("&amp;") and len(e) > 5 for e in ents),
        "zero_width": _cnt("[\u200b\u200c\u200d\ufeff]", deg) - _cnt("[\u200b\u200c\u200d\ufeff]", src),
        "nbsp": deg.count("\xa0") - src.count("\xa0"),
        "multi_space": _cnt("[ \xa0]{2,}", deg) - _cnt("[ \xa0]{2,}", src),
        "tabs": deg.count("\t") - src.count("\t"),
        "newlines": deg.count("\n") - src.count("\n") - deg.count("-\n") - deg.count("—\n"),
        "hyph_breaks": deg.count("-\n") + deg.count("—\n") - src.count("-\n"),
        "superscripts": _cnt("[†‡§¶]", deg) - _cnt("[†‡§¶]", src),
        "lost_spaces": len(src.split()) - len(stripped.split()),
        "digit_letter_swaps": (_cnt(r"(?<=[A-Za-z])[0-9](?=[A-Za-z])|(?<=[0-9])[OolISZB](?=[0-9])", deg)
                               - _cnt(r"(?<=[A-Za-z])[0-9](?=[A-Za-z])|(?<=[0-9])[OolISZB](?=[0-9])", src)),
        "case_flips": _cnt(r"(?<=[a-z])[A-Z](?=[a-z])", deg) - _cnt(r"(?<=[a-z])[A-Z](?=[a-z])", src),
        "mojibake": _cnt(_MOJI_RE, deg) - _cnt(_MOJI_RE, src),
        "ligatures": _cnt("[\ufb00-\ufb04]", deg) - _cnt("[\ufb00-\ufb04]", src),
        "diacritics_lost": sum(max(0, n - deg.count(c)) for c, n in Counter(c for c in src if _base_letter(c)).items()),
    }
    for k in PER_100W:
        m[k] = m[k] / words
    return m


# ------------------------------------------------------------------------- validate

def _load_jsonl(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _quantiles(xs: list[float]) -> tuple[float, float, float]:
    xs = sorted(xs)
    if not xs:
        return (float("nan"),) * 3
    return tuple(xs[min(len(xs) - 1, int(q * len(xs)))] for q in (0.1, 0.5, 0.9))


def existing_degraded_pairs(existing: Path) -> list[dict]:
    """Existing degraded rows with the text they were degraded from."""
    ctx = {}
    for name in ("train_with_context.jsonl", "test_with_context.jsonl"):
        for r in _load_jsonl(existing / name):
            ctx[r["funding_statement"]] = r["full_text"]
    pairs = []
    for name in ("train_degraded.jsonl", "test_degraded.jsonl", "synthetic_degraded.jsonl"):
        for r in _load_jsonl(existing / name):
            a = r["augmentation"]
            if not a:
                continue
            src = r["original"] if r["base_type"] == "clean" else ctx.get(r["original"])
            if src is None:  # synthetic_with_context.jsonl is not in the mirror
                continue
            pairs.append({"file": name, "base": r["base_type"], "tier": a["tier"], "families": a["degradations_applied"],
                          "seed": a["seed"], "src": src, "deg": r["funding_statement"], "funders": r["funders"]})
    return pairs


def recovered_distributions(existing: Path) -> dict:
    tiers, counts, combos, fam = Counter(), defaultdict(Counter), Counter(), Counter()
    total = 0
    for name in ("train_degraded.jsonl", "test_degraded.jsonl", "synthetic_degraded.jsonl"):
        for r in _load_jsonl(existing / name):
            a = r["augmentation"]
            if a:
                total += 1
                tiers[a["tier"]] += 1
                counts[a["tier"]][len(a["degradations_applied"])] += 1
                combos[(a["tier"], " + ".join(a["degradations_applied"]))] += 1
                for f in a["degradations_applied"]:
                    fam[f] += 1
    return {"total": total, "tiers": dict(tiers), "families_per_tier": {t: dict(sorted(c.items())) for t, c in counts.items()},
            "family_share": {f: fam[f] / total for f in FAMILIES}, "n_combos": len(combos)}


def label_preservation(pairs: list[dict]) -> dict:
    """How often a gold award ID / funder name is no longer verbatim in the degraded text."""
    ids_total = ids_broken = names_total = names_broken = 0
    for p in pairs:
        for f in p["funders"]:
            if f.get("funder_name") and f["funder_name"] in p["src"]:
                names_total += 1
                names_broken += f["funder_name"] not in p["deg"]
            for a in f.get("awards", []):
                for i in a.get("award_ids", []):
                    if i and i in p["src"]:
                        ids_total += 1
                        ids_broken += i not in p["deg"]
    return {"award_ids_in_src": ids_total, "award_ids_corrupted": ids_broken, "funder_names_in_src": names_total,
            "funder_names_corrupted": names_broken}


def cmd_validate(args: argparse.Namespace) -> None:
    existing = Path(args.existing)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    pairs = existing_degraded_pairs(existing)
    if args.limit:
        pairs = random.Random(0).sample(pairs, min(args.limit, len(pairs)))
    ours = []
    for p in pairs:
        ours.append(dict(p, deg=degrade(p["src"], p["tier"], p["families"], p["seed"], "en")))

    groups: dict[str, list[int]] = defaultdict(list)
    for i, p in enumerate(pairs):
        groups[f"tier={p['tier']}"].append(i)
        groups[f"base={p['base']}"].append(i)
        for f in p["families"]:
            groups[f"family={f}"].append(i)
        if len(p["families"]) == 1:
            groups[f"only={p['families'][0]}"].append(i)
    groups["all"] = list(range(len(pairs)))

    m_ex = [artifact_metrics(p["src"], p["deg"]) for p in pairs]
    m_us = [artifact_metrics(p["src"], p["deg"]) for p in ours]
    summary = {}
    for g, idx in sorted(groups.items()):
        summary[g] = {"n": len(idx)}
        for k in METRICS:
            a = [m_ex[i][k] for i in idx]
            b = [m_us[i][k] for i in idx]
            summary[g][k] = {"existing": statistics.fmean(a), "ours": statistics.fmean(b),
                             "existing_q": _quantiles(a), "ours_q": _quantiles(b)}
    tag_names = {"existing": Counter(), "ours": Counter()}
    for key, rows in (("existing", pairs), ("ours", ours)):
        for p in rows:
            for t in _TAG_RE.findall(p["deg"]):
                tag_names[key][t] += 1
    identical = {"existing": sum(p["src"] == p["deg"] for p in pairs), "ours": sum(p["src"] == p["deg"] for p in ours)}

    report = {"n_pairs": len(pairs), "recovered": recovered_distributions(existing), "summary": summary,
              "tag_names": {k: dict(v.most_common()) for k, v in tag_names.items()}, "identical_to_source": identical,
              "label_preservation": {"existing": label_preservation(pairs), "ours": label_preservation(ours)}}
    (out_dir / "validation.json").write_text(json.dumps(report, indent=1, ensure_ascii=False))
    (out_dir / "validation_report.md").write_text(_render_validation(report))
    print(_render_validation(report, brief=True))


def _render_validation(rep: dict, brief: bool = False) -> str:
    s = rep["summary"]
    lines = [f"# Degrader validation ({rep['n_pairs']} existing degraded rows re-degraded with their recorded tier/families)", ""]
    if not brief:
        rec = rep["recovered"]
        lines += ["## Recovered plan distribution", "", f"- degraded rows: {rec['total']}, distinct (tier, family set): {rec['n_combos']}",
                  f"- tiers: {rec['tiers']}", f"- families per tier: {rec['families_per_tier']}",
                  "- family share of degraded rows: " + ", ".join(f"{f} {v:.3f}" for f, v in rec["family_share"].items()), ""]
    lines += ["## NED / length ratio (p10 / p50 / p90, existing vs ours)", "",
              "| group | n | NED existing | NED ours | len ratio existing | len ratio ours |", "|---|---:|---|---|---|---|"]
    order = [f"tier={t}" for t in TIERS] + [f"only={f}" for f in FAMILIES] + [f"family={f}" for f in FAMILIES] + ["base=clean", "base=with_context", "all"]
    fmt = lambda q: "/".join(f"{x:.3f}" for x in q)
    for g in order:
        if g in s:
            lines.append(f"| {g} | {s[g]['n']} | {fmt(s[g]['ned']['existing_q'])} | {fmt(s[g]['ned']['ours_q'])} | "
                         f"{fmt(s[g]['len_ratio']['existing_q'])} | {fmt(s[g]['len_ratio']['ours_q'])} |")
    lines += ["", "## Artifact means per row (rates marked /100w are per 100 source words): existing -> ours", "",
              "| metric | " + " | ".join(TIERS) + " | family rows |", "|---|" + "---|" * (len(TIERS) + 1)]
    fam_of = {"tags": "markup_residue", "tags_unpaired": "markup_residue", "latex": "markup_residue", "dollar": "markup_residue",
              "entities": "markup_residue", "ent_160": "markup_residue", "ent_amp": "markup_residue",
              "zero_width": "normalization", "nbsp": "normalization", "multi_space": "normalization", "tabs": "normalization",
              "newlines": "normalization", "hyph_breaks": "pdf_extraction", "superscripts": "pdf_extraction",
              "lost_spaces": "pdf_extraction", "digit_letter_swaps": "ocr", "case_flips": "ocr", "mojibake": "encoding",
              "ligatures": "encoding", "diacritics_lost": "encoding"}
    for k in METRICS[2:]:
        name = k + (" /100w" if k in PER_100W else "")
        cells = [f"{s[f'tier={t}'][k]['existing']:.2f} -> {s[f'tier={t}'][k]['ours']:.2f}" for t in TIERS]
        fg = f"family={fam_of[k]}"
        cells.append(f"{fam_of[k]}: {s[fg][k]['existing']:.2f} -> {s[fg][k]['ours']:.2f}")
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    if not brief:
        lines += ["", "## Tag names (count over all rows)", "", "| tag | existing | ours |", "|---|---:|---:|"]
        for t in TAGS:
            lines.append(f"| {t} | {rep['tag_names']['existing'].get(t, 0)} | {rep['tag_names']['ours'].get(t, 0)} |")
        lines += ["", f"Degraded text identical to its source: existing {rep['identical_to_source']['existing']}, "
                      f"ours {rep['identical_to_source']['ours']}", "",
                  "## Label preservation", "", "Gold award IDs / funder names that occur verbatim in the source but not in the "
                  "degraded text (the gold label keeps the clean string in every variant):", "",
                  f"- existing: {rep['label_preservation']['existing']}", f"- ours: {rep['label_preservation']['ours']}"]
    return "\n".join(lines) + "\n"


# ----------------------------------------------------------------------------- demo

def _language_stats(groups: list[tuple[str, list[str]]], seeds: int) -> list[str]:
    """NED by tier (sampled plans) and the share of single-family mild passes that change nothing
    (ensure_change off), per language."""
    lines = ["## Per-language profile", "",
             f"Mean NED over {seeds} sampled plans per statement and tier (ensure_change off), and the share of "
             "single-family `mild` passes that leave the text unchanged. `en` is a sample of existing English statements.", "",
             "| lang | n | " + " | ".join(f"NED {t}" for t in TIERS) + " | " + " | ".join(f"no-op {f}" for f in FAMILIES) + " |",
             "|---|---:|" + "---:|" * (len(TIERS) + len(FAMILIES))]
    for lang, texts in groups:
        ned = defaultdict(list)
        noop = Counter()
        for text in texts:
            for k in range(seeds):
                for tier in TIERS:
                    rng = random.Random(derive_seed("stats", text, tier, k))
                    fams = sorted(rng.sample(FAMILIES, rng.randint(*TIER_FAMILY_COUNTS[tier])), key=FAMILIES.index)
                    out = degrade(text, tier, fams, derive_seed("stats", text, tier, k), lang, ensure_change=False)
                    ned[tier].append(levenshtein(text, out) / max(len(text), len(out)))
                for fam in FAMILIES:
                    noop[fam] += degrade(text, "mild", [fam], derive_seed("noop", text, fam, k), lang, ensure_change=False) == text
        total = len(texts) * seeds
        lines.append(f"| {lang} | {len(texts)} | " + " | ".join(f"{statistics.fmean(ned[t]):.3f}" for t in TIERS) + " | "
                     + " | ".join(f"{noop[f] / total:.2f}" for f in FAMILIES) + " |")
    return lines + [""]


def cmd_demo(args: argparse.Namespace) -> None:
    rows = _load_jsonl(Path(args.input))
    english = [r["original"] for r in _load_jsonl(Path(args.existing) / "test_degraded.jsonl")
               if r["base_type"] == "clean" and r["augmentation"] is None]
    groups = [("en", random.Random(0).sample(english, min(60, len(english)))),
              ("en 40-120 chars", [t for t in english if 40 <= len(t) <= 120][:60])]
    by_lang = defaultdict(list)
    for r in rows:
        by_lang[r.get("statement_language") or "?"].append(r["funding_statement"])
    groups += sorted(by_lang.items())
    lines = ["# Degrader on non-English statements", ""] + _language_stats(groups, args.seeds)
    lines += ["## Examples", "", "Each statement through each family alone at `medium`, then a `heavy` all-family pass.", ""]
    for r in rows[: args.n]:
        text, lang = r["funding_statement"], r.get("statement_language")
        lines += [f"## {r['id']} ({lang})", "", "```", text, "```", ""]
        for fam in FAMILIES:
            seed = derive_seed("demo", r["id"], fam)
            out = degrade(text, "medium", [fam], seed, lang)
            lines += [f"**{fam}** (medium, NED {levenshtein(text, out) / max(len(text), len(out)):.3f})", "", "```", repr(out)[1:-1], "```", ""]
        out = degrade(text, "heavy", list(FAMILIES), derive_seed("demo", r["id"], "all"), lang)
        lines += [f"**all five, heavy** (NED {levenshtein(text, out) / max(len(text), len(out)):.3f})", "", "```", repr(out)[1:-1], "```", ""]
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text("\n".join(lines))
    print(f"wrote {args.out}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    v = sub.add_parser("validate", help="compare against the existing degraded rows")
    v.add_argument("--existing", default=str(WORK_DIR / "existing"))
    v.add_argument("--out", default=str(WORK_DIR / "variants" / "validation"))
    v.add_argument("--limit", type=int, default=0, help="validate on a random subset (0 = all)")
    d = sub.add_parser("demo", help="before/after examples for a gold JSONL")
    d.add_argument("--input", default=str(WORK_DIR / "variants" / "standin" / "non_english_handwritten.jsonl"))
    d.add_argument("--out", default=str(WORK_DIR / "variants" / "validation" / "multilingual_examples.md"))
    d.add_argument("--n", type=int, default=50, help="statements to show as examples")
    d.add_argument("--seeds", type=int, default=20, help="plans per statement for the per-language table")
    d.add_argument("--existing", default=str(WORK_DIR / "existing"))
    args = ap.parse_args()
    {"validate": cmd_validate, "demo": cmd_demo}[args.cmd](args)


if __name__ == "__main__":
    main()
