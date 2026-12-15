import os, random
from collections import Counter
from itertools import accumulate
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


def load_targets(kind, kd_name, tr, va):
    """Training targets as {sentence id: token ids} for train and valid.
    kind="ref": the human references. kind="kd": a teacher's beam outputs written by make_kd.py to data/<kd_name>.pt
    (sequence-level KD). Evaluation always scores against the human references (d["ref"]), never these."""
    if kind == "ref":
        return dict(enumerate(tr["tgt"])), dict(enumerate(va["tgt"]))
    kd = torch.load(os.path.join(DATA, f"{kd_name}.pt"))
    print(f"KD targets from {kd_name}: teacher {kd['teacher']} beam {kd['beam']}, "
          f"train {len(kd['train'])} valid {len(kd['valid'])}", flush=True)
    return kd["train"], kd["valid"]


def keep_covered(ids, tgt, smoke, what):
    """Drop ids whose target is missing, empty or too long; outside smoke runs, refuse to silently lose >0.5%."""
    kept = [i for i in ids if i in tgt and 0 < len(tgt[i]) <= MAXLEN]
    lost = len(ids) - len(kept)
    if lost:
        print(f"{what}: dropped {lost}/{len(ids)} sentences without a usable target", flush=True)
    if not smoke and lost > 0.005 * len(ids):
        raise SystemExit(f"{what}: {lost}/{len(ids)} sentences lack targets; is the KD file complete?")
    return kept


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


class DraftNoiser:
    """Token-level draft noise against identity collapse: per token, with prob p * mix[i],
    substitute / delete / insert-after a token drawn from the target unigram distribution.
    Applied to a `frac` fraction of drafts, so the refiner still sees real (un-noised) drafts."""

    def __init__(self, tgt_seqs, p=0.0, frac=0.5, mix=(0.6, 0.2, 0.2), seed=0):
        self.p, self.frac = p, frac
        tot = sum(mix)
        self.mix = [m / tot for m in mix]
        cnt = Counter(t for s in tgt_seqs for t in s)
        self.pop, self.cw = list(cnt), list(accumulate(cnt.values()))
        self.rng = random.Random(seed)

    def sample(self):
        return self.rng.choices(self.pop, cum_weights=self.cw)[0]

    def apply(self, toks, p):
        """Noise every token of `toks` at total edit rate p (no `frac` gate)."""
        sub, dele = p * self.mix[0], p * (self.mix[0] + self.mix[1])
        out = []
        for t in toks:
            r = self.rng.random()
            if r < sub:
                out.append(self.sample())
            elif r < dele:
                continue
            elif r < p:
                out += [t, self.sample()]
            else:
                out.append(t)
        return out or list(toks)

    def __call__(self, toks):
        if self.p <= 0 or self.rng.random() >= self.frac:
            return list(toks)
        return self.apply(toks, self.p)

    def ref_draft(self, tgt, pmax):
        """Synthetic draft from a target: per-sentence edit rate ~ U(0, pmax), so some drafts are nearly clean
        (teaches "keep what is right") and some are heavily corrupted (teaches "fix what is wrong")."""
        return self.apply(tgt, self.rng.uniform(0, pmax))
