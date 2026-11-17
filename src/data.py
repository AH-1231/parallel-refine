import os, random
import torch
import sentencepiece as spm
from model import PAD, BOS, EOS

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")
MAXLEN = 256


def sp():
    return spm.SentencePieceProcessor(model_file=os.path.join(DATA, "spm.model"))


def load_split(name):
    cache = os.path.join(DATA, f"{name}.pt")
    if os.path.exists(cache):
        return torch.load(cache)
    s = sp()
    src = [l.rstrip("\n") for l in open(os.path.join(DATA, f"{name}.de"), encoding="utf-8")]
    tgt = [l.rstrip("\n") for l in open(os.path.join(DATA, f"{name}.en"), encoding="utf-8")]
    d = {"src": s.encode(src), "tgt": s.encode(tgt), "ref": tgt}
    torch.save(d, cache)
    return d


def fold_ids(k):
    return [int(x) for x in open(os.path.join(DATA, f"fold{k}.idx"))]


def pad(seqs, extra_eos=True):
    L = max(len(s) for s in seqs) + (1 if extra_eos else 0)
    t = torch.full((len(seqs), L), PAD, dtype=torch.long)
    for i, s in enumerate(seqs):
        s = list(s) + ([EOS] if extra_eos else [])
        t[i, :len(s)] = torch.tensor(s, dtype=torch.long)
    return t


def token_batches(ids, lens, max_tokens, shuffle=True, seed=0):
    """Group indices with similar length so that B * maxlen <= max_tokens."""
    rng = random.Random(seed)
    order = sorted(ids, key=lambda i: (lens[i], rng.random()))
    batches, cur, cur_max = [], [], 0
    for i in order:
        m = max(cur_max, lens[i] + 1)
        if cur and m * (len(cur) + 1) > max_tokens:
            batches.append(cur)
            cur, m = [], lens[i] + 1
        cur.append(i)
        cur_max = m
    if cur:
        batches.append(cur)
    if shuffle:
        rng.shuffle(batches)
    return batches


def detok(s, ids_list):
    return [s.decode([t for t in ids if t > 3]) for ids in ids_list]


def strip(row):
    out = []
    for t in row:
        if t == EOS:
            break
        if t != PAD:
            out.append(t)
    return out
