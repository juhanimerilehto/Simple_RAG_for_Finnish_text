"""Extractive Finnish PDF search and version comparison, entirely local."""

from __future__ import annotations

import base64
from collections import Counter, defaultdict, deque
import hashlib
from functools import lru_cache
import threading

import math
from pathlib import Path
import re
import unicodedata

import fitz

_PDF_LOCK = threading.RLock()


DEFAULT_QUERY = "Mitä tilapäinen kotihoito tarkoittaa?"
STOP = set(
    """mitä miten mikä minkä miksi kuinka missä kuka ketkä kenen kun jotta sekä myös
muuttui muuttunut muutos muutoksia muuttuu muutettiin muuttunutko koskeva koskee
on ovat oli olla ollut kertoo kerrotaan tarkoittaa määritelty annetaan mukaan
uusi vanha versio versiossa asiakirja asiakirjassa dokumentti pdf osalta vai tai
saa voi onko voiko kuuluu mitä paljon monta että siis siellä saako milloin""".split()
)
HEADING = re.compile(r"^(\d{1,2}(?:\.\d{1,2})*)\.?\s+([A-ZÄÖÅ][^\n]{1,125})$")
BULLET = re.compile(r"^(?:[•▪◦*–-]|\d{1,2}\))(\s+|$)")
NEG = re.compile(r"\b(?:ei|eikä|eivät|eivätkä|ilman|paitsi|kielletty|ei\s+saa)\b", re.I)


def _clean(text):
    return " ".join(unicodedata.normalize("NFC", text).split())


def _paths(a, data):
    if a.get("path") and (a.get("old") or a.get("new")):
        raise ValueError("Choose either a file/folder or a pair of editions.")
    if a.get("path"):
        path = Path(a["path"]).expanduser()
        if path.is_dir():
            paths = sorted(
                (
                    p
                    for p in path.iterdir()
                    if p.suffix.lower() == ".pdf" and p.is_file()
                ),
                key=lambda p: p.name,
            )
            if not paths:
                raise ValueError("No PDFs in the selected folder.")
            if len(paths) == 2 and {p.name for p in paths} == {"old.pdf", "new.pdf"}:
                paths = [path / "old.pdf", path / "new.pdf"]
        else:
            paths = [path]
    elif a.get("old") or a.get("new"):
        if not (a.get("old") and a.get("new")):
            raise ValueError("Provide both editions, or use path for one document.")
        paths = [Path(a["old"]).expanduser(), Path(a["new"]).expanduser()]
    else:
        paths = [data / "old.pdf", data / "new.pdf"]
    for path in paths:
        if not path.is_file() or path.suffix.casefold() != ".pdf":
            raise FileNotFoundError(f"Missing PDF: {path}")
    ids = (
        ["old", "new"]
        if len(paths) == 2
        else [f"doc{i + 1}" for i in range(len(paths))]
    )
    return dict(zip(ids, paths))


def _clauses(texts):
    # Numbered headings persist across page breaks. A list item or a short
    # exception remains a standalone retrieval unit even if it is only two words.
    section = heading = ""
    for number, raw in enumerate(texts, 1):
        lines = [_clean(line) for line in raw.splitlines()]
        if (
            any(s.casefold() == "sisällys" for s in lines[:8])
            and sum(bool(HEADING.match(s)) for s in lines) > 3
        ):
            continue
        chunks = []
        current = []

        def flush():
            if current:
                chunks.append((section, heading, " ".join(current)))
                current.clear()

        for line in lines:
            if not line or line == str(number) or ("www." in line and "|" in line):
                flush()
                continue
            match = HEADING.match(line)
            if match:
                flush()
                # A numbered sentence can be the complete policy clause.
                # Preserve the surrounding section for these list items.
                if not line.endswith((".", "!", "?")):
                    section, heading = match.groups()
                    continue
                line = match[2]
            bullet = BULLET.match(line)
            if bullet:
                flush()
                line = line[bullet.end() :]
            if line:
                current.append(line)
                if line.endswith((".", "!", "?", ":", ";")):
                    flush()
        flush()
        for sec, title, passage in chunks:
            parts = re.split(r"(?<=[.!?;])\s+(?=[A-ZÄÖÅ])", passage)
            for s in parts:
                if s and not re.fullmatch(r"[\s.·\d]+", s):
                    yield {"page": number, "section": sec, "heading": title, "quote": s}


def _document(key, path):
    raw = path.read_bytes()
    # Content is the cache key so replacing a PDF in place invalidates its entry.
    # Limit retained input to four 8 MiB PDFs and serialize native PDF access.
    parser = _cached_document if len(raw) <= 8 * 1024**2 else _parse_document
    with _PDF_LOCK:
        return parser(key, path, raw)


def _parse_document(key, path, raw):
    with fitz.open(stream=raw, filetype="pdf") as pdf:
        if pdf.needs_pass:
            raise ValueError(f"{path.name} is encrypted.")
        texts = [p.get_text() for p in pdf]
    first = _clean(texts[0]) if texts else ""
    pattern = r"(?<!\d)(\d{1,2}\.\d{1,2}\.\d{4})"
    date = re.search(pattern + r"\s+alkaen", first, re.I) or re.search(pattern, first)
    info = {
        "id": key,
        "file": path.name,
        "pages": len(texts),
        "date": date[1] if date else "",
        "sha256": hashlib.sha256(raw).hexdigest(),
        "blank_pages": [n for n, s in enumerate(texts, 1) if not s.strip()],
    }
    return info, list(_clauses(texts))


_cached_document = lru_cache(maxsize=4)(_parse_document)


def _tokens(text):
    return set(
        t
        for t in re.findall(r"[^\W_]+", text.casefold())
        if (len(t) > 2 or t.isdigit() or t == "ei") and t not in STOP
    )


def _match(term, tokens):
    if term in tokens:
        return 1.0
    if len(term) < 4 or term.isdigit():
        return 0.0
    best = 0
    for word in tokens:
        if len(word) < 4 or word[:4] != term[:4]:
            continue
        common = 4
        while common < min(len(term), len(word)) and term[common] == word[common]:
            common += 1
        if common >= max(4, min(len(term), len(word)) * 0.62):
            best = max(best, 0.52 + 0.43 * common / max(len(term), len(word)))
    return best


def _lsa(clauses, question):
    """Corpus-local latent semantic analysis. Only refines supported lexical hits."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.decomposition import TruncatedSVD
    from sklearn.metrics.pairwise import cosine_similarity
    from threadpoolctl import threadpool_limits

    if len(clauses) < 3:
        return None
    vec = TfidfVectorizer(
        analyzer="char_wb", ngram_range=(3, 4), min_df=1, max_features=18000
    )
    x = vec.fit_transform([r["quote"] for r in clauses])
    if x.shape[1] < 3:
        return None
    with threadpool_limits(limits=1):
        svd = TruncatedSVD(
            n_components=min(32, min(x.shape) - 1), random_state=42, n_iter=4
        )
        matrix = svd.fit_transform(x)
        return cosine_similarity(svd.transform(vec.transform([question])), matrix)[0]


def _search(info, clauses, question, semantic, warnings):
    query = sorted(_tokens(question))
    vectors = None
    if semantic and query:
        try:
            vectors = _lsa(clauses, question)
        except (ImportError, ValueError) as err:
            warnings.append(f"LSA unavailable: {err}")
        if vectors is None:
            warnings.append(f"{info['file']}: lexical search only.")
    method = "lexical+lsa" if vectors is not None else "lexical"
    hits = []
    terms = [_tokens(c["quote"]) for c in clauses]
    # Finnish compound topics are often stated once in a section and then omitted.
    # Section evidence contributes a smaller bonus than words in the cited sentence.
    context = defaultdict(set)
    for clause, bag in zip(clauses, terms):
        if clause["section"]:
            context[clause["section"]].update(bag)
    support = {k: [0.39 * _match(q, bag) for q in query] for k, bag in context.items()}
    freq = Counter(term for words in terms for term in words)
    weights = {
        q: 1 + min(2, math.log((1 + len(terms)) / (1 + freq[q])) * 0.3) for q in query
    }
    for i, (clause, words) in enumerate(zip(clauses, terms)):
        if not query:
            break
        title = _tokens(clause["heading"])
        body = [_match(q, words) for q in query]
        relevance = [
            max(v, 0.40 * _match(q, title), c)
            for q, v, c in zip(
                query, body, support.get(clause["section"], [0] * len(query))
            )
        ]
        covered = sum(v >= 0.60 for v in body)
        if covered < max(1, math.ceil(0.55 * len(query))) or (
            len(query) == 1 and body[0] < 0.75
        ):
            continue
        score = sum(weights[q] * v for q, v in zip(query, relevance)) / sum(
            weights.values()
        )
        if not clause["quote"].endswith((".", "?", "!")):
            score *= 0.94
        if any(q.isdigit() and q not in words for q in query):
            continue
        if vectors is not None:
            score += 0.10 * float(vectors[i])
        hits.append({**clause, "score": round(score, 5)})
    hits.sort(key=lambda h: -h["score"])
    results = []
    seen = set()
    for hit in hits:
        if hit["quote"] not in seen:
            seen.add(hit["quote"])
            results.append(hit)
        if len(results) == 5:
            break
    return {
        **info,
        "abstained": not results,
        "method": method,
        **(
            results[0]
            if results
            else {"quote": "", "page": None, "section": "", "heading": "", "score": 0.0}
        ),
        "hits": results,
    }


def _page(path, a):
    number = int(a["page"])
    raw = path.read_bytes()
    if a.get("sha256") and hashlib.sha256(raw).hexdigest() != a["sha256"]:
        raise ValueError("The PDF changed. Search again to refresh the citation.")
    with _PDF_LOCK, fitz.open(stream=raw, filetype="pdf") as pdf:
        if not 1 <= number <= len(pdf):
            raise ValueError("Invalid page number.")
        page = pdf[number - 1]
        text = _clean(page.get_text())
        quote = _clean(a.get("quote") or "")
        rects = []
        if quote and quote in text:
            words = page.get_text("words")
            full = " ".join(_clean(w[4]) for w in words)
            start = full.find(quote)
            if start >= 0:
                position = 0
                lines = {}
                for w in words:
                    size = len(_clean(w[4]))
                    if position < start + len(quote) and position + size > start:
                        key = w[5:7]
                        box = fitz.Rect(w[:4])
                        lines[key] = lines.get(key, box) | box
                    position += size + 1
                rects = list(lines.values())
            else:
                rects = page.search_for(quote)
        for rect in rects:
            page.draw_rect(rect, color=None, fill=(1, 0.76, 0.08), fill_opacity=0.42)
        scale = min(1.7, 1900 / max(page.rect.width, page.rect.height))
        pix = page.get_pixmap(matrix=fitz.Matrix(scale, scale), alpha=False)
        image = "data:image/png;base64," + base64.b64encode(pix.tobytes("png")).decode(
            "ascii"
        )
        return {"image": image, "text": text, "matched": bool(rects), "page": number}


def run(a: dict, data: Path):
    op = a.get("op", "search")
    paths = _paths(a, data)
    if op == "page":
        key = a.get("id")
        if key not in paths:
            raise ValueError("Choose a valid document.")
        return _page(paths[key], a)
    folder_search = bool(
        op == "search" and a.get("path") and Path(a["path"]).expanduser().is_dir()
    )
    docs, skipped = [], []
    for key, path in paths.items():
        try:
            docs.append(_document(key, path))
        except (ValueError, RuntimeError, OSError) as exc:
            if not folder_search:
                raise
            skipped.append(f"{path.name}: unreadable PDF ({exc})")
    if not docs:
        raise ValueError("No readable PDFs in the selected folder.")
    warnings = skipped + [
        f"{meta['file']}: no extractable text on pages {meta['blank_pages']}."
        for meta, _ in docs
        if meta["blank_pages"]
    ]
    result = {
        "documents": [d for d, _ in docs],
        "warnings": warnings,
        "skipped": len(skipped),
        "historical_example": [meta["sha256"] for meta, _ in docs]
        == [
            "99cdb0b96b1e2970dc4a5b50f65083fa8c06aa269ca7c46c27cd80c197b1ff35",
            "65ec0f98990d71420b9810f44c4e490772241f54edadf3492c1c50043fe13321",
        ],
    }
    if op == "compare":
        if len(docs) != 2:
            raise ValueError("Comparison requires exactly two PDFs.")
        if not all(rows for _, rows in docs):
            raise ValueError(
                "Both PDFs need extractable text to compare. Check for scans."
            )
        warnings.append(
            "Omission from an edition does not establish that a service ended."
        )
        return {**result, **_compare(docs[0][1], docs[1][1])}
    if op != "search":
        raise ValueError("Unknown operation.")
    question = a.get("question", DEFAULT_QUERY).strip()
    if not question:
        raise ValueError("Enter a question.")
    answers = [
        _search(info, clauses, question, a.get("semantic", False), warnings)
        for info, clauses in docs
    ]
    result.update(question=question, answers=answers, method=answers[0]["method"])
    return result


def _grams(text):
    text = " " + text.casefold() + " "
    return {text[i : i + 3] for i in range(len(text) - 2)}


def _compare(left, right):
    """Match exact text first. Then pair similar clauses once, in descending similarity."""
    exact = defaultdict(deque)
    for j, item in enumerate(right):
        exact[item["quote"]].append(j)
    used_left, used_right = set(), set()
    results = []
    counts = {kind: 0 for kind in ["changed", "moved", "added", "removed", "unchanged"]}

    def add(kind, i, j, score):
        old = left[i] if i is not None else None
        new = right[j] if j is not None else None
        if i is not None:
            used_left.add(i)
        if j is not None:
            used_right.add(j)
        counts[kind] += 1
        if kind != "unchanged":
            results.append(
                {
                    "kind": kind,
                    "old": old,
                    "new": new,
                    "score": round(score, 4),
                    "negation_changed": bool(
                        old
                        and new
                        and bool(NEG.search(old["quote"]))
                        != bool(NEG.search(new["quote"]))
                    ),
                }
            )

    for i, clause in enumerate(left):
        match = exact.get(clause["quote"])
        if match:
            j = match.popleft()
            moved = any(clause[k] != right[j][k] for k in ("section", "page"))
            add("moved" if moved else "unchanged", i, j, 1)
    # Rare shared trigrams narrow the search while keeping short clauses eligible.
    index = defaultdict(list)
    grams = {}
    for j, clause in enumerate(right):
        if j in used_right:
            continue
        grams[j] = _grams(clause["quote"])
        for gram in grams[j]:
            index[gram].append(j)
    pairs = []
    for i, clause in enumerate(left):
        if i in used_left:
            continue
        old = _grams(clause["quote"])
        shortlist = Counter(
            j for g in old if len(index[g]) <= max(8, len(grams) // 5) for j in index[g]
        )
        for _, j in sorted((-n, j) for j, n in shortlist.items())[:20]:
            new = grams[j]
            score = 2 * len(old & new) / (len(old) + len(new))
            # A long unchanged phrase is informative even when both ends were rewritten.
            if 0.32 <= score < 0.43:
                before = clause["quote"].casefold().split()
                after = right[j]["quote"].casefold()
                if any(
                    len(part) >= 24 and part in after
                    for part in (
                        " ".join(before[k : k + 3]).rstrip(".,;:")
                        for k in range(len(before) - 2)
                    )
                ):
                    score += 0.11
            if score >= 0.43:
                pairs.append((-score, i, j))
    for negative, i, j in sorted(pairs):
        if i not in used_left and j not in used_right:
            add("changed", i, j, -negative)
    for i in range(len(left)):
        if i not in used_left:
            add("removed", i, None, 0)
    for j in range(len(right)):
        if j not in used_right:
            add("added", None, j, 0)
    order = {"changed": 0, "moved": 1, "added": 2, "removed": 3}
    results.sort(key=lambda c: (order[c["kind"]], (c["old"] or c["new"])["page"]))
    return {"changes": results, "counts": counts}
