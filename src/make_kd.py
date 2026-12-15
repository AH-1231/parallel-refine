"""Sequence-level KD targets (Kim & Rush 2016): the teacher AR model beam-decodes every train and valid source,
and its outputs replace the human references as training targets (train_ar.py / train_refiner.py --targets kd).
Test is never distilled: evaluation always scores against the human references.

The teacher (default: strong2) was trained on all of train, so its train outputs are partly memorised and closer
to the references than its test outputs; the printed train-vs-valid BLEU shows how much."""
import argparse, os, time
import torch
import sacrebleu
from model import build_ar, beam_search
from data import load_split, fold_ids, pad, token_batches, sp, detok, strip, MAXLEN, ROOT

p = argparse.ArgumentParser()
p.add_argument("--teacher", default="strong2")
p.add_argument("--beam", type=int, default=5)
p.add_argument("--lenpen", type=float, default=1.0)
p.add_argument("--max_tokens", type=int, default=6000, help="source tokens per batch (times beam on the GPU)")
p.add_argument("--out", default="kd_strong2")
p.add_argument("--smoke", action="store_true", help="first 2000 sentences of each fold + 300 valid")
args = p.parse_args()
dev = "cuda" if torch.cuda.is_available() else "cpu"
amp = dict(device_type="cuda", dtype=torch.bfloat16) if dev == "cuda" else dict(device_type="cpu", enabled=False)

c = torch.load(os.path.join(ROOT, "ckpt", args.teacher, "best.pt"), map_location=dev)
teacher = build_ar(c["cfg"], c.get("arch", "seq2seq")).to(dev).eval()
teacher.load_state_dict(c["state"])
s = sp()


def run(srcs, ids):
    lens = {i: len(srcs[i]) for i in ids}
    res = {}
    with torch.no_grad(), torch.autocast(**amp):
        for b in token_batches(ids, lens, args.max_tokens, shuffle=False):
            out = beam_search(teacher, pad([srcs[i] for i in b]).to(dev), beam=args.beam, lenpen=args.lenpen)
            for i, r in zip(b, out.tolist()):
                res[i] = strip(r)
    return res


def report(name, d, out, ids):
    hyp, ref = detok(s, [out[i] for i in ids]), [d["ref"][i] for i in ids]
    bl = sacrebleu.corpus_bleu(hyp, [ref])
    empty = sum(len(out[i]) == 0 for i in ids)
    long_ = sum(len(out[i]) > MAXLEN for i in ids)
    print(f"{name}: {len(ids)} sents, teacher-vs-reference BLEU {bl.score:.2f} chrF "
          f"{sacrebleu.corpus_chrf(hyp, [ref]).score:.2f} len_ratio {bl.sys_len / bl.ref_len:.3f} "
          f"identical-to-ref {sum(h == r for h, r in zip(hyp, ref)) / len(ids):.3f} empty {empty} >MAXLEN {long_}",
          flush=True)


tr, va, te = load_split("train"), load_split("valid"), load_split("test")
src_ok = lambda d, ids: [i for i in ids if 0 < len(d["src"][i]) <= MAXLEN]
if args.smoke:
    tr_ids = src_ok(tr, fold_ids("A"))[:2000] + src_ok(tr, fold_ids("B"))[:2000]
    va_ids = list(range(300))
else:
    tr_ids = src_ok(tr, range(len(tr["src"])))
    va_ids = list(range(len(va["src"])))

t0 = time.time()
out = {"teacher": args.teacher, "beam": args.beam, "lenpen": args.lenpen}
out["valid"] = run(va["src"], va_ids)
report("valid", va, out["valid"], va_ids)
t1 = time.time()
out["train"] = run(tr["src"], tr_ids)
dt = time.time() - t1
print(f"train: {len(tr_ids)} sents in {dt:.0f}s ({len(tr_ids) / dt:.1f} sent/s); "
      f"all {len(tr['src'])} train would take ~{len(tr['src']) / (len(tr_ids) / dt) / 60:.0f} min", flush=True)
report("train", tr, out["train"], tr_ids)

# the motivating example (test line 6302): the teacher should pick ONE reading consistently
ex = 6301
print("test 6302 src :", s.decode(te["src"][ex]))
print("test 6302 ref :", te["ref"][ex])
print("test 6302 KD  :", detok(s, run(te["src"], [ex]).values())[0], flush=True)
for i in tr_ids[:5]:
    print("train ref:", tr["ref"][i], "\n   KD   :", detok(s, [out["train"][i]])[0])

torch.save(out, os.path.join(ROOT, "data", f"{args.out}.pt"))
print(f"saved data/{args.out}.pt in {time.time() - t0:.0f}s", flush=True)
