"""Copy-draft sanity check: a refiner trained with --targets draft should reproduce its input draft.

For each K, the CTC blank penalty is chosen on valid by BLEU against the draft, then applied to test. Reports
  bleu_vs_draft : BLEU(refiner output, draft)  -- ~100 means the draft pathway carries the full token sequence
  copy_rate     : fraction of outputs whose token sequence equals the draft exactly
  bleu_vs_ref   : BLEU against the human reference (should be close to the draft's own 25.78)
Other refiners (e.g. tok_bi, rn_mix) can be added for comparison, using their own tuned penalties."""
import argparse, json, os
import torch
import sacrebleu
from model import Refiner, refiner_inputs, PAD
from data import load_split, pad, token_batches, sp, detok, ROOT

p = argparse.ArgumentParser()
p.add_argument("--refiner", default="copy_draft")
p.add_argument("--compare", default="", help="other refiners, decoded at K=4 with tuned penalties")
p.add_argument("--blank_pen", default="", help="tune_blank JSON(s) joined by '+', for --compare")
p.add_argument("--drafts", default="drafts_v2.pt")
p.add_argument("--Ks", default="1,2,4,8")
p.add_argument("--pens", default="0,0.5,1,1.5,2,3")
p.add_argument("--out", default="sanity_copy")
p.add_argument("--smoke", action="store_true")
args = p.parse_args()
dev = "cuda" if torch.cuda.is_available() else "cpu"
amp = dict(device_type="cuda", dtype=torch.bfloat16) if dev == "cuda" else dict(device_type="cpu", enabled=False)
s = sp()
D = torch.load(os.path.join(ROOT, "data", args.drafts))
splits = {}
for name in ("valid", "test"):
    d = load_split(name)
    n = len(d["src"]) if not args.smoke else 200
    splits[name] = (d, [list(D[f"{name}_greedy"][i]) for i in range(n)], n)


def load(name):
    c = torch.load(os.path.join(ROOT, "ckpt", name, "best.pt"), map_location=dev)
    m = Refiner(**c["cfg"]).to(dev).eval()
    m.load_state_dict(c["state"])
    return m, c["step"]


def decode(model, K, split, pens):
    d, drafts, n = splits[split]
    ids = list(range(n))
    lens = {i: max(len(d["src"][i]), len(drafts[i])) + 8 for i in ids}
    outs = {pn: {} for pn in pens}
    with torch.no_grad(), torch.autocast(**amp):
        for b in token_batches(ids, lens, 8192, shuffle=False):
            x = refiner_inputs(model, None, pad([d["src"][i] for i in b]).to(dev), pad([drafts[i] for i in b]).to(dev))
            lo = model(*x, K, 0).float()
            for pn in pens:
                l2 = lo.clone(); l2[..., PAD] -= pn
                for i, o in zip(b, model.decode(l2, x[4])):
                    outs[pn][i] = o
    return {pn: [outs[pn][i] for i in ids] for pn in pens}


def score(hyp, split):
    d, drafts, n = splits[split]
    h = detok(s, hyp)
    return {"bleu_vs_draft": round(sacrebleu.corpus_bleu(h, [detok(s, drafts)]).score, 2),
            "copy_rate": round(sum(a == b for a, b in zip(hyp, drafts)) / n, 4),
            "bleu_vs_ref": round(sacrebleu.corpus_bleu(h, [d["ref"][:n]]).score, 2)}


res = {"draft_bleu_vs_ref": score(splits["test"][1], "test")["bleu_vs_ref"], "sanity": {}, "compare": {}}
model, step = load(args.refiner)
res["sanity_step"] = step
pens = [float(x) for x in args.pens.split(",")]
for K in [int(k) for k in args.Ks.split(",")]:
    va = {pn: score(h, "valid") for pn, h in decode(model, K, "valid", pens).items()}
    best = max(pens, key=lambda pn: va[pn]["bleu_vs_draft"])
    te = score(decode(model, K, "test", [best])[best], "test")
    res["sanity"][f"K{K}"] = {"blank_pen": best, "valid": va[best], "test": te}
    print(args.refiner, f"K{K}", "pen", best, "test", te, flush=True)

pen_tab = {}
for f in filter(None, args.blank_pen.split("+")):
    pen_tab.update({k: v["best_pen"] for k, v in json.load(open(os.path.join(ROOT, f))).items()})
for r in filter(None, args.compare.split(",")):
    m, _ = load(r)
    pn = float(pen_tab.get(f"{r}_K4", 1.5))
    te = score(decode(m, 4, "test", [pn])[pn], "test")
    res["compare"][f"{r}_K4"] = {"blank_pen": pn, "test": te}
    print(r, "K4 pen", pn, "test", te, flush=True)

os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
json.dump(res, open(os.path.join(ROOT, "results", f"{args.out}.json"), "w"), indent=1)
print(json.dumps(res, indent=1))
