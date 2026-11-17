"""Train the weight-shared bidirectional latent refiner on cross-fitted drafts (drafters frozen)."""
import argparse, json, math, os, random, time
import torch
import torch.nn.functional as F
import sacrebleu
from model import Seq2Seq, Refiner, drafter_states, PAD, EOS
from data import load_split, pad, token_batches, sp, detok, ROOT

p = argparse.ArgumentParser()
p.add_argument("--name", required=True)
p.add_argument("--drafts", default="drafts.pt")
p.add_argument("--drafterA", default="drafterA")
p.add_argument("--drafterB", default="drafterB")
p.add_argument("--Ks", default="1,2,4,8")
p.add_argument("--layers", type=int, default=2)
p.add_argument("--src_layers", type=int, default=2)
p.add_argument("--d", type=int, default=512)
p.add_argument("--ff", type=int, default=1024)
p.add_argument("--heads", type=int, default=4)
p.add_argument("--drop", type=float, default=0.2)
p.add_argument("--causal", action="store_true")
p.add_argument("--no_draft", action="store_true")
p.add_argument("--ctc", action="store_true")
p.add_argument("--upsample", type=int, default=1)
p.add_argument("--steps", type=int, default=30000)
p.add_argument("--max_tokens", type=int, default=8192)
p.add_argument("--lr", type=float, default=5e-4)
p.add_argument("--warmup", type=int, default=4000)
p.add_argument("--ls", type=float, default=0.1)
p.add_argument("--eval_every", type=int, default=2000)
p.add_argument("--seed", type=int, default=1)
p.add_argument("--smoke", action="store_true")
args = p.parse_args()

random.seed(args.seed); torch.manual_seed(args.seed)
dev = "cuda" if torch.cuda.is_available() else "cpu"
amp = dict(device_type="cuda", dtype=torch.bfloat16) if dev == "cuda" else dict(device_type="cpu", enabled=False)
out_dir = os.path.join(ROOT, "ckpt", args.name)
os.makedirs(out_dir, exist_ok=True)
Ks = [int(k) for k in args.Ks.split(",")]


def load(name):
    ck = torch.load(os.path.join(ROOT, "ckpt", name, "best.pt"), map_location=dev)
    m = Seq2Seq(**ck["cfg"]).to(dev).eval()
    m.load_state_dict(ck["state"])
    for q in m.parameters():
        q.requires_grad_(False)
    return m


drafters = [load(args.drafterA), load(args.drafterB)]
tr, va = load_split("train"), load_split("valid")
D = torch.load(os.path.join(ROOT, "data", args.drafts))
V = sp().get_piece_size()
cfg = dict(V=V, d_draft=drafters[0].d, d=args.d, h=args.heads, ff=args.ff, layers=args.layers,
           src_layers=args.src_layers, drop=args.drop, causal=args.causal, no_draft=args.no_draft,
           ctc=args.ctc, upsample=args.upsample)
model = Refiner(**cfg).to(dev)
print(f"refiner params {sum(p.numel() for p in model.parameters())/1e6:.2f}M", flush=True)
opt = torch.optim.Adam(model.parameters(), lr=args.lr, betas=(0.9, 0.98), weight_decay=1e-4)
sched = torch.optim.lr_scheduler.LambdaLR(
    opt, lambda s: min((s + 1) / args.warmup, math.sqrt(args.warmup / (s + 1))))

groups = {0: [], 1: []}
for i, (toks, g) in D["train"].items():
    if len(toks) > 0:
        groups[g].append(i)
lens = {i: max(len(tr["src"][i]), len(tr["tgt"][i]), len(D["train"][i][0])) + 8 for g in groups for i in groups[g]}


def make_target(refs, C):
    t = torch.full((len(refs), C), PAD, dtype=torch.long)
    trunc = 0
    for j, r in enumerate(refs):
        r = list(r) + [EOS]
        if len(r) > C:
            trunc += 1
            r = r[:C]
        t[j, :len(r)] = torch.tensor(r)
    return t, trunc


def refine_loss(lo, cmask, refs, ls=0.0, reduction="mean"):
    """Returns (loss, n_target_tokens, n_infeasible)."""
    if args.ctc:
        lp = F.log_softmax(lo.float(), -1).transpose(0, 1)  # (T, B, V)
        in_len = model.canvas_mask(cmask).sum(1)
        tl = torch.tensor([len(r) for r in refs], device=dev)
        tg = torch.cat([torch.tensor(r, dtype=torch.long) for r in refs]).to(dev)
        tot = F.ctc_loss(lp, tg, in_len, tl, blank=PAD, reduction="sum", zero_infinity=True)
        n = int(tl.sum())
        bad = int((tl > in_len).sum())
        return (tot / n if reduction == "mean" else tot), n, bad
    tgt, bad = make_target(refs, cmask.size(1))
    tgt = tgt.to(dev)
    n = int(tgt.ne(PAD).sum())
    loss = F.cross_entropy(lo.float().view(-1, V), tgt.view(-1), ignore_index=PAD, label_smoothing=ls,
                           reduction=reduction)
    return loss, n, bad


def step_batch(src_list, draft_list, g):
    src = pad(src_list).to(dev)
    draft = pad(draft_list).to(dev)
    with torch.no_grad(), torch.autocast(**amp):
        mem, m, h, dmask, cmask = drafter_states(drafters[g], src, draft)
    return mem, m, h, dmask, cmask


va_ids = list(range(len(va["src"]))) if not args.smoke else list(range(300))
va_draft = D["valid_greedy"]
va_lens = {i: max(len(va["src"][i]), len(va_draft[i])) + 8 for i in va_ids}


def evaluate(bleu=False):
    model.eval()
    s = sp()
    res = {}
    with torch.no_grad(), torch.autocast(**amp):
        for K in sorted(set(Ks + [max(Ks) * 2])):
            tot, n, hyps, refs, copies = 0.0, 0, [], [], 0
            for b in token_batches(va_ids, va_lens, 8192, shuffle=False):
                mem, m, h, dmask, cmask = step_batch([va["src"][i] for i in b], [va_draft[i] for i in b], 0)
                lo = model(mem, m, h, dmask, cmask, K, 0).float()
                l_, n_, _ = refine_loss(lo, cmask, [va["tgt"][i] for i in b], reduction="sum")
                tot += l_.item(); n += n_
                if bleu:
                    out = model.decode(lo, cmask)
                    hyps += out
                    refs += [va["ref"][i] for i in b]
                    copies += sum(o == list(va_draft[i]) for o, i in zip(out, b))
            res[f"nll_K{K}"] = tot / n
            if bleu:
                res[f"bleu_K{K}"] = sacrebleu.corpus_bleu(detok(s, hyps), [refs]).score
                res[f"copy_K{K}"] = copies / len(va_ids)
    model.train()
    res["val_nll"] = sum(res[f"nll_K{K}"] for K in Ks) / len(Ks)
    return res


batches = []
for g in (0, 1):
    for b in token_batches(groups[g], lens, args.max_tokens, shuffle=True, seed=args.seed):
        batches.append((g, b))
step, best, t0, ep, trunc_tot, n_tot = 0, float("inf"), time.time(), 0, 0, 0
log = open(os.path.join(out_dir, "log.jsonl"), "a")
model.train()
while step < args.steps:
    random.Random(args.seed + ep).shuffle(batches)
    for g, b in batches:
        if args.smoke and step >= args.steps:
            break
        mem, m, h, dmask, cmask = step_batch([tr["src"][i] for i in b], [D["train"][i][0] for i in b], g)
        K = random.choice(Ks)
        with torch.autocast(**amp):
            lo = model(mem, m, h, dmask, cmask, K, g)
        loss, _, tr_n = refine_loss(lo, cmask, [tr["tgt"][i] for i in b], ls=args.ls)
        trunc_tot += tr_n; n_tot += len(b)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); sched.step(); step += 1
        if step % 200 == 0:
            print(f"step {step} K {K} loss {loss.item():.3f} trunc {trunc_tot/max(n_tot,1):.4f} "
                  f"{time.time()-t0:.0f}s", flush=True)
        if step % args.eval_every == 0 or step == args.steps:
            r = evaluate(bleu=(step % (args.eval_every * 5) == 0 or step == args.steps))
            r.update(step=step, time=time.time() - t0, trunc_rate=trunc_tot / max(n_tot, 1))
            print(json.dumps(r), flush=True)
            log.write(json.dumps(r) + "\n"); log.flush()
            if r["val_nll"] < best:
                best = r["val_nll"]
                torch.save({"cfg": cfg, "state": model.state_dict(), "step": step, "args": vars(args)},
                           os.path.join(out_dir, "best.pt"))
        if step >= args.steps:
            break
    ep += 1
print("done best val_nll", best, flush=True)
