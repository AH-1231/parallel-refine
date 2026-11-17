"""Cross-fitted drafts: fold-A train sentences drafted by drafter B and vice versa;
valid/test drafted by drafter A (greedy, plus beam-5 for the drafter baseline)."""
import argparse, os, time
import torch
import sacrebleu
from model import Seq2Seq, greedy, beam_search
from data import load_split, fold_ids, pad, token_batches, sp, detok, strip, MAXLEN, ROOT

p = argparse.ArgumentParser()
p.add_argument("--drafterA", default="drafterA")
p.add_argument("--drafterB", default="drafterB")
p.add_argument("--out", default="drafts.pt")
p.add_argument("--smoke", action="store_true")
args = p.parse_args()
dev = "cuda" if torch.cuda.is_available() else "cpu"
amp = dict(device_type="cuda", dtype=torch.bfloat16) if dev == "cuda" else dict(device_type="cpu", enabled=False)


def load(name):
    ck = torch.load(os.path.join(ROOT, "ckpt", name, "best.pt"), map_location=dev)
    m = Seq2Seq(**ck["cfg"]).to(dev).eval()
    m.load_state_dict(ck["state"])
    return m


def run(model, srcs, ids, fn, max_tokens=12000):
    lens = {i: len(srcs[i]) for i in ids}
    res = {}
    with torch.no_grad(), torch.autocast(**amp):
        for b in token_batches(ids, lens, max_tokens, shuffle=False):
            out = fn(model, pad([srcs[i] for i in b]).to(dev)).tolist()
            for i, r in zip(b, out):
                res[i] = strip(r)
    return res


s = sp()
dA, dB = load(args.drafterA), load(args.drafterB)
tr, va, te = load_split("train"), load_split("valid"), load_split("test")
keep = lambda d, ids: [i for i in ids if 0 < len(d["src"][i]) <= MAXLEN and 0 < len(d["tgt"][i]) <= MAXLEN]
fa, fb = keep(tr, fold_ids("A")), keep(tr, fold_ids("B"))
if args.smoke:
    fa, fb = fa[:300], fb[:300]
out = {"train": {}}
t0 = time.time()
for ids, model, g in ((fa, dB, 1), (fb, dA, 0)):  # drafter index: 0 = A, 1 = B
    for i, toks in run(model, tr["src"], ids, greedy).items():
        out["train"][i] = (toks, g)
print(f"train drafts {len(out['train'])} in {time.time()-t0:.0f}s", flush=True)
for name, d in (("valid", va), ("test", te)):
    ids = list(range(len(d["src"]))) if not args.smoke else list(range(300))
    g = run(dA, d["src"], ids, greedy)
    bm = run(dA, d["src"], ids, lambda m, x: beam_search(m, x, beam=5), max_tokens=4000)
    out[f"{name}_greedy"] = [g[i] for i in ids]
    out[f"{name}_beam"] = [bm[i] for i in ids]
    refs = [d["ref"][i] for i in ids]
    print(name, "drafterA greedy BLEU", sacrebleu.corpus_bleu(detok(s, out[f"{name}_greedy"]), [refs]).score,
          "beam5", sacrebleu.corpus_bleu(detok(s, out[f"{name}_beam"]), [refs]).score, flush=True)
# check that cross-fitted train drafts have test-like error rates (reserved subset)
for g, ids in ((1, fa), (0, fb)):
    sub = ids[:3000]
    hyp = detok(s, [out["train"][i][0] for i in sub])
    ref = s.decode([tr["tgt"][i] for i in sub])
    print(f"cross-fit train drafts (drafter {'AB'[g]}) BLEU on 3000 sents:",
          sacrebleu.corpus_bleu(hyp, [ref]).score, flush=True)
torch.save(out, os.path.join(ROOT, "data", args.out))
print("saved", flush=True)
