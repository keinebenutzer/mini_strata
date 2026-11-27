# /// script
# requires-python = ">=3.12"
# dependencies = []
# ///
"""Gemma-4 SPM-BPE (vocab.json + merges.txt, byte_encode=false, space->U+2581).
Belegt in journal/tokenizer-gemma4.md. Round-Trip-Anker: 'Hallo Welt' -> [45890, 30335]."""
import json, re, sys
from pathlib import Path

PACK = Path("/workspace/hermes/gemma4/tools") if False else Path(__file__).resolve().parent.parent / "tokenizer_gemma4" / "tokenizer"

def load():
    vocab = json.load(open(PACK / "vocab.json"))                 # token -> id
    inv = {i: t for t, i in vocab.items()}
    ranks = {}
    for r, line in enumerate(open(PACK / "merges.txt")):
        parts = line.split()
        if len(parts) != 2:
            continue
        a, b = parts
        ranks[(a, b)] = r
    return vocab, inv, ranks

def encode(text, vocab, ranks, bos=True):
    # Normalizer: Leerzeichen -> U+2581; Newlines bleiben eigene Brocken
    norm = text.replace(" ", "\u2581")
    ids = [2] if bos else []
    for chunk in re.findall(r"[^\n]+|\n+", norm):
        pieces = list(chunk)
        while True:
            best, best_rank = None, None
            for i in range(len(pieces) - 1):
                r = ranks.get((pieces[i], pieces[i + 1]))
                if r is not None and (best_rank is None or r < best_rank):
                    best, best_rank = i, r
            if best is None:
                break
            merged = pieces[best] + pieces[best + 1]
            new = []
            i = 0
            while i < len(pieces):
                if i == best:
                    new.append(merged); i += 2
                else:
                    new.append(pieces[i]); i += 1
            pieces = new
        unk = 3
        for p in pieces:
            ids.append(vocab.get(p, unk))
    return ids

def decode(ids, inv):
    s = "".join(inv.get(i, "") for i in ids)
    return s.replace("\u2581", " ")

if __name__ == "__main__":
    vocab, inv, ranks = load()
    mode = sys.argv[1] if len(sys.argv) > 1 else "selftest"
    if mode == "selftest":
        ids = encode("Hallo Welt", vocab, ranks)
        print("encode('Hallo Welt') =", ids)
        print("decode([45890,30335]) =", repr(decode([45890, 30335], inv)))
        probe = "Erkläre in drei Sätzen, was ein Mixture-of-Experts-Modell ist."
        e = encode(probe, vocab, ranks)
        print("roundtrip ok:", decode(e, inv) == probe, "| ids:", len(e))
    elif mode == "encode":
        print(" ".join(map(str, encode(sys.argv[2], vocab, ranks))))
    elif mode == "decode":
        print(decode([int(x) for x in sys.argv[2:]], inv))
