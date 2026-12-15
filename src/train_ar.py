"""Train an AR seq2seq model (fold drafter or strong AR baseline), or with --rewriter an AR rewriter
that reads (source, draft tokens) and is trained on the same cross-fitted drafts as the refiner."""
import argparse, json, math, os, time
import torch
import torch.nn.functional as F
from model import build_ar, PAD, BOS, EOS, greedy
from data import (load_split, load_targets, keep_covered, fold_ids, pad, token_batches, sp, detok, strip,
                  DraftNoiser, MAXLEN, ROOT)
import sacrebleu

p = argparse.ArgumentParser()
p.add_argument("--name", required=True)
p.add_argument("--fold", default="all", choices=["all", "A", "B"])
p.add_argument("--d", type=int, default=512)
p.add_argument("--ff", type=int, default=1024)
p.add_argument("--heads", type=int, default=4)
p.add_argument("--enc", type=int, default=6)
p.add_argument("--dec", type=int, default=6)
p.add_argument("--drop", type=float, default=0.3)
p.add_argument("--attn_drop", type=float, default=None)
p.add_argument("--act_drop", type=float, default=None)
p.add_argument("--steps", type=int, default=40000)
p.add_argument("--max_tokens", type=int, default=8192)
p.add_argument("--lr", type=float, default=7e-4)
p.add_argument("--warmup", type=int, default=4000)
p.add_argument("--ls", type=float, default=0.1)
p.add_argument("--eval_every", type=int, default=2000)
p.add_argument("--seed", type=int, default=1)
p.add_argument("--rewriter", action="store_true", help="AR rewriter baseline reading draft tokens")
p.add_argument("--drafts", default="drafts_v2.pt", help="cross-fitted drafts (rewriter only)")
p.add_argument("--noise", type=float, default=0.0)
p.add_argument("--noise_frac", type=float, default=0.5)
p.add_argument("--noise_mix", default="0.6,0.2,0.2")
p.add_argument("--targets", default="ref", choices=["ref", "kd"], help="train on references or teacher outputs")
p.add_argument("--kd", default="kd_strong2", help="KD file in data/ (from make_kd.py), with --targets kd")
p.add_argument("--smoke", action="store_true")
args = p.parse_args()

torch.manual_seed(args.seed)
dev = "cuda" if torch.cuda.is_available() else "cpu"
amp = dict(device_type="cuda", dtype=torch.bfloat16) if dev == "cuda" else dict(device_type="cpu", enabled=False)
out_dir = os.path.join(ROOT, "ckpt", args.name)
os.makedirs(out_dir, exist_ok=True)

tr, va = load_split("train"), load_split("valid")
tr_tgt, va_tgt = load_targets(args.targets, args.kd, tr, va)
if args.rewriter:  # every cross-fitted train sentence, drafted by the drafter that did not see it
    D = torch.load(os.path.join(ROOT, "data", args.drafts))
    tr_draft = {i: toks for i, (toks, g) in D["train"].items() if len(toks) > 0}
    ids = sorted(tr_draft)
    va_draft = D["valid_greedy"]
else:
    ids = list(range(len(tr["src"]))) if args.fold == "all" else fold_ids(args.fold)
    tr_draft = va_draft = None
ids = [i for i in ids if 0 < len(tr["src"][i]) <= MAXLEN]
ids = keep_covered(ids, tr_tgt, args.smoke, "train")
if args.smoke:
    ids = ids[:2000]
lens = {i: max(len(tr["src"][i]) + (len(tr_draft[i]) if args.rewriter else 0), len(tr_tgt[i])) for i in ids}
noiser = DraftNoiser([tr_tgt[i] for i in ids], p=args.noise, frac=args.noise_frac,
                     mix=[float(x) for x in args.noise_mix.split(",")], seed=args.seed)
V = sp().get_piece_size()
cfg = dict(V=V, d=args.d, h=args.heads, ff=args.ff, enc_layers=args.enc, dec_layers=args.dec, drop=args.drop,
           attn_drop=args.attn_drop, act_drop=args.act_drop)
arch = "rewriter" if args.rewriter else "seq2seq"
model = build_ar(cfg, arch).to(dev)
print(f"params {sum(p.numel() for p in model.parameters())/1e6:.2f}M train sents {len(ids)}", flush=True)
opt = torch.optim.Adam(model.parameters(), lr=args.lr, betas=(0.9, 0.98), eps=1e-8, weight_decay=1e-4)
sched = torch.optim.lr_scheduler.LambdaLR(
    opt, lambda s: min((s + 1) / args.warmup, math.sqrt(args.warmup / (s + 1))))


def batch(d, tgts, b, drafts=None, noise=False):
    src = pad([d["src"][i] for i in b], extra_eos=True)
    tgt = pad([tgts[i] for i in b], extra_eos=True)
    ys_in = torch.cat([torch.full((len(b), 1), BOS, dtype=torch.long), tgt[:, :-1]], 1)
    draft = None
    if drafts is not None:
        draft = pad([noiser(drafts[i]) if noise else drafts[i] for i in b], extra_eos=True).to(dev)
    return src.to(dev), ys_in.to(dev), tgt.to(dev), draft


def fwd(src, ys_in, draft):
    return model(src, ys_in) if draft is None else model(src, ys_in, draft)


va_ids = list(range(len(va["src"]))) if not args.smoke else list(range(200))
assert all(i in va_tgt for i in va_ids), "valid targets missing (KD file must cover every valid id used)"
va_lens = {i: max(len(va["src"][i]) + (len(va_draft[i]) if args.rewriter else 0), len(va_tgt[i]))
           for i in va_ids}


def evaluate(bleu=False):
    model.eval()
    tot, n = 0.0, 0
    hyps, refs = [], []
    with torch.no_grad(), torch.autocast(**amp):
        for b in token_batches(va_ids, va_lens, 8192, shuffle=False):
            src, ys_in, tgt, draft = batch(va, va_tgt, b, va_draft)
            lo = fwd(src, ys_in, draft).float()
            tot += F.cross_entropy(lo.view(-1, V), tgt.view(-1), ignore_index=PAD, reduction="sum").item()
            n += tgt.ne(PAD).sum().item()
            if bleu:
                out = greedy(model, src, draft).tolist()
                hyps += [strip(r) for r in out]
                refs += [va["ref"][i] for i in b]
    model.train()
    res = {"val_nll": tot / n}
    if bleu:
        res["val_bleu_greedy"] = sacrebleu.corpus_bleu(detok(sp(), hyps), [refs]).score
    return res


step, best, t0, ep = 0, float("inf"), time.time(), 0
log = open(os.path.join(out_dir, "log.jsonl"), "a")
model.train()
while step < args.steps:
    for b in token_batches(ids, lens, args.max_tokens, shuffle=True, seed=args.seed + ep):
        src, ys_in, tgt, draft = batch(tr, tr_tgt, b, tr_draft, noise=True)
        with torch.autocast(**amp):
            lo = fwd(src, ys_in, draft)
        loss = F.cross_entropy(lo.float().view(-1, V), tgt.view(-1), ignore_index=PAD, label_smoothing=args.ls)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); sched.step(); step += 1
        if step % 200 == 0:
            print(f"step {step} loss {loss.item():.3f} lr {sched.get_last_lr()[0]:.2e} {time.time()-t0:.0f}s", flush=True)
        if step % args.eval_every == 0 or step == args.steps:
            r = evaluate(bleu=(step % (args.eval_every * 5) == 0 or step == args.steps))
            r.update(step=step, time=time.time() - t0)
            print(json.dumps(r), flush=True)
            log.write(json.dumps(r) + "\n"); log.flush()
            if r["val_nll"] < best:
                best = r["val_nll"]
                torch.save({"cfg": cfg, "arch": arch, "state": model.state_dict(), "step": step, "args": vars(args)},
                           os.path.join(out_dir, "best.pt"))
        if step >= args.steps:
            break
    ep += 1
print("done best val_nll", best, flush=True)
