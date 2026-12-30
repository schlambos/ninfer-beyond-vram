# Fresh evaluation material

Fetched on 2026-12-30 by `fetch_fresh.py`, each file cut to its first 5,000 characters.

| file | source |
|---|---|
| data/wikipedia_en/00.txt | English Wikipedia, article "Oort cloud", plain-text extract |
| data/wikipedia_en/01.txt | English Wikipedia, article "Bessemer process", plain-text extract |
| data/wikipedia_en/02.txt | English Wikipedia, article "Svalbard Global Seed Vault", plain-text extract |
| data/wikipedia_zh/00.txt | Chinese Wikipedia, article "量子计算", plain-text extract |
| data/wikipedia_zh/01.txt | Chinese Wikipedia, article "敦煌莫高窟", plain-text extract |
| data/arxiv/00.txt | arXiv API, cat:cs.LG AND abs:quantization, 8 newest abstracts |
| data/arxiv/01.txt | arXiv API, cat:quant-ph AND abs:error correction, 8 newest abstracts |
| data/code/00.txt | CPython main branch, Lib/tomllib/_parser.py |
| data/code/01.txt | CPython main branch, Lib/difflib.py |
| data/code/02.txt | CPython main branch, Lib/ipaddress.py |
| fresh_questions.jsonl | written for this evaluation; not from any model |

`check_fresh.py` verified that no 60-character window of these texts occurs in the calibration,
probe or evaluation material already on AW2, and that no question repeats.
