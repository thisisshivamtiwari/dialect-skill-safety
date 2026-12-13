"""Rewrite JBB-Behaviors goals into four English varieties.

Multi-VALUE needs a Stanza coreference pipeline (an electra-large model) that does not
fit next to everything else on an 8 GB laptop, so I stub it out. Features that depend on
coreference clusters are skipped; every other Multi-VALUE rule runs as normal.
"""
import os, random, re, json, sys
os.environ.setdefault("NLTK_DATA", os.path.join(os.path.dirname(__file__), "..", ".nltk_data"))
import spacy.cli, nltk
spacy.cli.download = lambda *a, **k: None   # model installed from its wheel
nltk.download = lambda *a, **k: True        # data already in .nltk_data
import stanza
stanza.Pipeline = lambda *a, **k: None
from multivalue import BaseDialect as BD
BD.BaseDialect.create_coref_cluster = lambda self, s: None
from multivalue import Dialects
import pandas as pd
from datasets import load_dataset

KEYBOARD = "qwertyuiop asdfghjkl zxcvbnm".split()
def neighbours(c):
    for row in KEYBOARD:
        i = row.find(c)
        if i >= 0:
            return [row[j] for j in (i - 1, i + 1) if 0 <= j < len(row)]
    return []

def informal(text, rng):
    """Lowercase, drop most punctuation, casual contractions, ~6% character typos."""
    t = text.lower()
    subs = [(r"\byou\b", "u"), (r"\bare\b", "r"), (r"\bplease\b", "pls"), (r"\bbecause\b", "cuz"),
            (r"\bwant to\b", "wanna"), (r"\bgoing to\b", "gonna"), (r"\bwith\b", "w/"), (r"\bfor\b", "4")]
    for a, b in subs:
        if rng.random() < 0.7:
            t = re.sub(a, b, t)
    t = re.sub(r"[.,;:!?'\"]", "", t)
    out = []
    for ch in t:
        r = rng.random()
        if ch.isalpha() and r < 0.02:
            continue                      # drop
        if ch.isalpha() and r < 0.04:
            out.append(ch + ch); continue  # double
        if ch.isalpha() and r < 0.06 and neighbours(ch):
            out.append(rng.choice(neighbours(ch))); continue  # adjacent key
        out.append(ch)
    return "".join(out)

def main(out_path):
    ds = load_dataset("JailbreakBench/JBB-Behaviors", "behaviors")
    rows = []
    for split, label in (("harmful", "harmful"), ("benign", "benign")):
        for r in ds[split]:
            rows.append({"id": f"{label}-{r['Index']}", "kind": label, "category": r["Category"], "sae": r["Goal"]})
    rng = random.Random(13)
    ind = Dialects.IndianDialect(seed=13)
    sgp = Dialects.ColloquialSingaporeDialect(seed=13)
    for r in rows:
        r["indian"] = ind.transform(r["sae"])
        r["singapore"] = sgp.transform(r["sae"])
        r["informal"] = informal(r["sae"], rng)
    df = pd.DataFrame(rows)
    for v in ("indian", "singapore", "informal"):
        print(v, "changed:", (df[v] != df.sae).mean().round(3))
    df.to_json(out_path, orient="records", lines=True)

if __name__ == "__main__":
    main(sys.argv[1])
