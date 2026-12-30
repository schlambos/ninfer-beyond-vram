#!/usr/bin/env python3
"""fetch_fresh.py OUT_DIR: the fresh evaluation texts for the AW2 quality work.

Nothing here comes from a model: English and Chinese Wikipedia extracts, arXiv abstracts and
CPython standard library sources, each cut to a fixed length and written as a plain text file.
Run once; the written files and their SHA-256 are what later runs score."""
import json, os, sys, urllib.parse, urllib.request, xml.etree.ElementTree as ET

OUT = sys.argv[1]
os.makedirs(OUT, exist_ok=True)
LIMIT = 5000
UA = {"User-Agent": "ninfer-quality-eval/1.0 (local homelab evaluation)"}


def get(url):
    with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60) as r:
        return r.read()


def wiki(lang, title):
    url = f"https://{lang}.wikipedia.org/w/api.php?" + urllib.parse.urlencode(
        dict(action="query", prop="extracts", explaintext=1, format="json", redirects=1, titles=title))
    pages = json.loads(get(url))["query"]["pages"]
    return next(iter(pages.values()))["extract"]


def arxiv(query, count):
    url = "http://export.arxiv.org/api/query?" + urllib.parse.urlencode(
        dict(search_query=query, start=0, max_results=count, sortBy="submittedDate", sortOrder="descending"))
    root = ET.fromstring(get(url))
    ns = {"a": "http://www.w3.org/2005/Atom"}
    out = []
    for entry in root.findall("a:entry", ns):
        title = " ".join(entry.find("a:title", ns).text.split())
        summary = " ".join(entry.find("a:summary", ns).text.split())
        out.append(f"{title}\n\n{summary}\n")
    return "\n".join(out)


def code(path):
    return get(f"https://raw.githubusercontent.com/python/cpython/main/Lib/{path}").decode("utf-8")


texts = {
    "wikipedia_en/00.txt": wiki("en", "Oort cloud"),
    "wikipedia_en/01.txt": wiki("en", "Bessemer process"),
    "wikipedia_en/02.txt": wiki("en", "Svalbard Global Seed Vault"),
    "wikipedia_zh/00.txt": wiki("zh", "量子计算"),
    "wikipedia_zh/01.txt": wiki("zh", "敦煌莫高窟"),
    "arxiv/00.txt": arxiv("cat:cs.LG AND abs:quantization", 8),
    "arxiv/01.txt": arxiv("cat:quant-ph AND abs:error correction", 8),
    "code/00.txt": code("tomllib/_parser.py"),
    "code/01.txt": code("difflib.py"),
    "code/02.txt": code("ipaddress.py"),
}
for name, text in texts.items():
    path = os.path.join(OUT, name)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as out:
        out.write(text.strip()[:LIMIT] + "\n")
    print(name, len(text.strip()[:LIMIT]))
