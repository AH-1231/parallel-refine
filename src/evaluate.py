"""Test-set evaluation: quality (BLEU/chrF + paired bootstrap), repair/damage, edit types,
latency at batch 1 / 64, and FLOPs per sentence."""
import argparse, json, os, time
import numpy as np
import torch
import sacrebleu
from sacrebleu.metrics import BLEU
from torch.utils.flop_counter import FlopCounterMode
from model import Seq2Seq, Refiner, greedy, beam_search, drafter_states
from data import load_split, pad, token_batches, sp, detok, strip, ROOT

p = argparse.ArgumentParser()
p.add_argument("--drafter", default="drafterA")
p.add_argument("--unshared", default="ref_unshared8")
p.add_argument("--strong", default="strong")
p.add_argument("--refiners", default="ref_bi,ref_causal,ref_nodraft,ref_unshared8")
p.add_argument("--main", default="ref_bi")
p.add_argument("--causal", default="ref_causal")
p.add_argument("--drafts", default="drafts.pt")
p.add_argument("--out", default="test_results")
p.add_argument("--smoke", action="store_true")
args = p.parse_args()
dev = "cuda" if torch.cuda.is_available() else "cpu"
amp = dict(device_type="cuda", dtype=torch.bfloat16) if dev == "cuda" else dict(device_type="cpu", enabled=False)
s = sp()


def ck(name):
    return torch.load(os.path.join(ROOT, "ckpt", name, "best.pt"), map_location=dev)


def load_ar(name):
    c = ck(name)
    m = Seq2Seq(**c["cfg"]).to(dev).eval()
    m.load_state_dict(c["state"])
    return m


def load_ref(name):
    c = ck(name)
    m = Refiner(**c["cfg"]).to(dev).eval()
    m.load_state_dict(c["state"])
    return m, c["args"]


te = load_split("test")
D = torch.load(os.path.join(ROOT, "data", args.drafts))
N = len(D["test_greedy"]) if not args.smoke else 300
ids = list(range(N))
refs = [te["ref"][i] for i in ids]
lens = {i: len(te["src"][i]) for i in ids}
drafter, strong = load_ar(args.drafter), load_ar(args.strong)
refiners = {r: load_ref(r) for r in args.refiners.split(",") if os.path.exists(os.path.join(ROOT, "ckpt", r, "best.pt"))}


def run_ar(model, fn, max_tokens=12000):
    out = {}
    with torch.no_grad(), torch.autocast(**amp):
        for b in token_batches(ids, lens, max_tokens, shuffle=False):
            for i, r in zip(b, fn(model, pad([te["src"][i] for i in b]).to(dev)).tolist()):
                out[i] = strip(r)
    return [out[i] for i in ids]


def run_ref(model, K, drafts):
    out = {}
    dl = {i: max(lens[i], len(drafts[i])) + 8 for i in ids}
    with torch.no_grad(), torch.autocast(**amp):
        for b in token_batches(ids, dl, 8192, shuffle=False):
            mem, m, h, dmask, cmask = drafter_states(drafter, pad([te["src"][i] for i in b]).to(dev),
                                                     pad([drafts[i] for i in b]).to(dev))
            for i, o in zip(b, model.decode(model(mem, m, h, dmask, cmask, K, 0).float(), cmask)):
                out[i] = o
    return [out[i] for i in ids]


systems = {
    "drafter_greedy": D["test_greedy"][:N],
    "drafter_beam5": D["test_beam"][:N],
    "strong_greedy": run_ar(strong, greedy),
    "strong_beam5": run_ar(strong, lambda m, x: beam_search(m, x, beam=5), max_tokens=4000),
}
for r, (m, a) in refiners.items():
    Ks = [int(k) for k in a["Ks"].split(",")]
    for K in sorted(set(Ks + [max(Ks) * 2, 16] if len(Ks) > 1 else Ks)):
        systems[f"{r}_K{K}"] = run_ref(m, K, D["test_greedy"])
    if r == args.main:
        for K in (1, 4):  # refine beam drafts too
            systems[f"{r}_K{K}_beamdraft"] = run_ref(m, K, D["test_beam"])
hyps = {k: detok(s, v) for k, v in systems.items()}

bleu = BLEU()
stats = {k: np.array(bleu._extract_corpus_statistics(h, [refs])) for k, h in hyps.items()}
rng = np.random.default_rng(0)
boot = rng.integers(0, N, size=(1000, N))


def bscore(st):
    return bleu._compute_score_from_stats(st.sum(0).tolist()).score


def paired(a, b):
    d = np.array([bscore(stats[a][ix]) - bscore(stats[b][ix]) for ix in boot])
    return {"delta": bscore(stats[a]) - bscore(stats[b]), "ci95": [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]}


def lev_ops(a, b):
    n, m = len(a), len(b)
    D_ = np.zeros((n + 1, m + 1), dtype=np.int32)
    D_[:, 0] = np.arange(n + 1); D_[0, :] = np.arange(m + 1)
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            D_[i, j] = min(D_[i - 1, j] + 1, D_[i, j - 1] + 1, D_[i - 1, j - 1] + (a[i - 1] != b[j - 1]))
    i, j, sub, ins, dele = n, m, 0, 0, 0
    while i > 0 or j > 0:
        if i > 0 and j > 0 and D_[i, j] == D_[i - 1, j - 1] + (a[i - 1] != b[j - 1]):
            sub += a[i - 1] != b[j - 1]; i -= 1; j -= 1
        elif j > 0 and D_[i, j] == D_[i, j - 1] + 1:
            ins += 1; j -= 1
        else:
            dele += 1; i -= 1
    return sub, ins, dele


def edit_mix(src_h, tgt_h):
    tot = np.zeros(3)
    for a, b in zip(src_h, tgt_h):
        tot += lev_ops(a.split(), b.split())
    return dict(zip(["sub", "ins", "del"], (tot / max(tot.sum(), 1)).round(4).tolist())) | {"edits_per_sent": float(tot.sum() / len(src_h))}


res = {"N": N, "systems": {}}
schrf = {}
for k, h in hyps.items():
    res["systems"][k] = {"bleu": round(sacrebleu.corpus_bleu(h, [refs]).score, 2),
                         "chrf": round(sacrebleu.corpus_chrf(h, [refs]).score, 2)}
    schrf[k] = np.array([sacrebleu.sentence_chrf(x, [r]).score for x, r in zip(h, refs)])
base = "drafter_greedy"
for k in hyps:
    if k.startswith(tuple(refiners)):
        draft_key = "drafter_beam5" if k.endswith("beamdraft") else base
        dlt = schrf[k] - schrf[draft_key]
        res["systems"][k].update(
            copy_rate=round(float(np.mean([a == b for a, b in zip(systems[k], systems[draft_key])])), 4),
            repair_rate=round(float((dlt > 5).mean()), 4), damage_rate=round(float((dlt < -5).mean()), 4))
res["edit_mix_draft_to_ref"] = edit_mix(hyps[base], refs)
for K in (1, 4, 8):
    k = f"{args.main}_K{K}"
    if k in hyps:
        res[f"edit_mix_draft_to_{k}"] = edit_mix(hyps[base], hyps[k])
res["bootstrap"] = {}
for k in hyps:
    if k.startswith(args.main) or k.startswith(args.causal) or k == "strong_beam5":
        res["bootstrap"][f"{k}_vs_drafter_greedy"] = paired(k, base)
        res["bootstrap"][f"{k}_vs_strong_greedy"] = paired(k, "strong_greedy")
for K in (1, 2, 4, 8):
    if f"{args.main}_K{K}" in hyps and f"{args.causal}_K{K}" in hyps:
        res["bootstrap"][f"bi_vs_causal_K{K}"] = paired(f"{args.main}_K{K}", f"{args.causal}_K{K}")

# ---------- latency and FLOPs ----------
sub = list(range(min(512, N)))
srcs = [te["src"][i] for i in sub]


def pipe_strong(x, beam=1):
    return greedy(strong, x) if beam == 1 else beam_search(strong, x, beam=beam)


def pipe_refine(model, K):
    def f(x):
        d = greedy(drafter, x)
        mem, m, h, dmask, cmask = drafter_states(drafter, x, d)
        return model(mem, m, h, dmask, cmask, K, 0).argmax(-1)
    return f


pipes = {"strong_greedy": pipe_strong, "strong_beam5": lambda x: pipe_strong(x, 5),
         "drafter_greedy": lambda x: greedy(drafter, x)}
if args.main in refiners:
    for K in (1, 2, 4, 8):
        pipes[f"{args.main}_K{K}"] = pipe_refine(refiners[args.main][0], K)
if args.unshared in refiners:
    pipes[f"{args.unshared}_K1"] = pipe_refine(refiners[args.unshared][0], 1)


def timeit(f, bs, n_sent):
    batches = [srcs[i:i + bs] for i in range(0, n_sent, bs)]
    with torch.no_grad(), torch.autocast(**amp):
        for b in batches[:3]:
            f(pad(b).to(dev))
        if dev == "cuda":
            torch.cuda.synchronize()
        t = time.perf_counter()
        for b in batches:
            f(pad(b).to(dev))
        if dev == "cuda":
            torch.cuda.synchronize()
    return 1000 * (time.perf_counter() - t) / n_sent


res["latency_ms_per_sent"], res["gflops_per_sent"] = {}, {}
for k, f in pipes.items():
    res["latency_ms_per_sent"][k] = {"bs1": round(timeit(f, 1, min(128, len(sub))), 3),
                                     "bs64": round(timeit(f, 64, len(sub)), 3)}
    x = pad(srcs[:64]).to(dev)
    with torch.no_grad(), torch.autocast(**amp), FlopCounterMode(display=False) as fc:
        f(x)
    res["gflops_per_sent"][k] = round(fc.get_total_flops() / 64 / 1e9, 4)

os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
json.dump(res, open(os.path.join(ROOT, "results", f"{args.out}.json"), "w"), indent=1)
for k, v in hyps.items():
    with open(os.path.join(ROOT, "results", f"{args.out}.{k}.txt"), "w") as f:
        f.write("\n".join(v) + "\n")
print(json.dumps(res, indent=1))
