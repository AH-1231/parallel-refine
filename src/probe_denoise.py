"""Can a token refiner repair errors at all? Feed it noised human references as drafts (known, controlled errors)
and compare BLEU before / after refinement, next to the same refiner on real AR drafts.

  draft BLEU   = BLEU(noised reference, reference)
  refined BLEU = BLEU(refiner(source, noised reference), reference)
  gain         = refined - draft, with a paired-bootstrap 95% CI

no-draft refiners ignore the draft and serve as the "translate from scratch" line. Token refiners only."""
import argparse, json, os
import numpy as np
import torch
from sacrebleu.metrics import BLEU
from model import Refiner, refiner_inputs, PAD
from data import load_split, pad, token_batches, sp, detok, DraftNoiser, ROOT

p = argparse.ArgumentParser()
p.add_argument("--refiners", required=True)
p.add_argument("--drafts", default="drafts_v2.pt", help="for the real-AR-draft row")
p.add_argument("--split", default="test", choices=["valid", "test"])
p.add_argument("--levels", default="0,0.1,0.2,0.3,0.5")
p.add_argument("--K", type=int, default=4)
p.add_argument("--blank_pen", default="1.5", help="number, or tune_blank JSON(s) joined by '+' (per model/K)")
p.add_argument("--out", default="probe_denoise")
p.add_argument("--smoke", action="store_true")
args = p.parse_args()
dev = "cuda" if torch.cuda.is_available() else "cpu"
amp = dict(device_type="cuda", dtype=torch.bfloat16) if dev == "cuda" else dict(device_type="cpu", enabled=False)
s = sp()
d = load_split(args.split)
tr = load_split("train")
N = len(d["src"]) if not args.smoke else 300
ids = list(range(N))
refs = [d["ref"][i] for i in ids]
D = torch.load(os.path.join(ROOT, "data", args.drafts))
pens = {}
for f in args.blank_pen.split("+"):
    if f.endswith(".json"):
        pens.update({k: v["best_pen"] for k, v in json.load(open(os.path.join(ROOT, f))).items()})
default_pen = float(args.blank_pen) if not args.blank_pen.endswith(".json") else 1.5

# one fixed set of noised drafts per level, shared by every refiner (same rng seed)
noiser = DraftNoiser(tr["tgt"], seed=0)
draft_sets = {"ar_greedy": [D[f"{args.split}_greedy"][i] for i in ids]}
for lv in [float(x) for x in args.levels.split(",")]:
    draft_sets[f"noise{lv:g}"] = [noiser.apply(d["tgt"][i], lv) if lv > 0 else list(d["tgt"][i]) for i in ids]

bleu = BLEU()
boot = np.random.default_rng(0).integers(0, N, size=(1000, N))
score = lambda st: bleu._compute_score_from_stats(st.sum(0).tolist()).score


def stats(h):
    return np.array(bleu._extract_corpus_statistics(detok(s, h), [refs]))


def refine(model, drafts, pen):
    out = {}
    lens = {i: max(len(d["src"][i]), len(drafts[i])) + 8 for i in ids}
    with torch.no_grad(), torch.autocast(**amp):
        for b in token_batches(ids, lens, 8192, shuffle=False):
            x = refiner_inputs(model, None, pad([d["src"][i] for i in b]).to(dev), pad([drafts[i] for i in b]).to(dev))
            lo = model(*x, args.K, 0).float()
            lo[..., PAD] -= pen
            for i, o in zip(b, model.decode(lo, x[4])):
                out[i] = o
    return [out[i] for i in ids]


res = {"split": args.split, "K": args.K, "N": N, "draft_bleu": {}, "refiners": {}}
dstats = {k: stats(v) for k, v in draft_sets.items()}
for k in draft_sets:
    res["draft_bleu"][k] = round(score(dstats[k]), 2)
print("draft BLEU", res["draft_bleu"], flush=True)
for r in args.refiners.split(","):
    c = torch.load(os.path.join(ROOT, "ckpt", r, "best.pt"), map_location=dev)
    model = Refiner(**c["cfg"]).to(dev).eval(); model.load_state_dict(c["state"])
    assert model.draft_input == "tokens", f"{r}: probe needs a token-input refiner"
    pen = float(pens.get(f"{r}_K{args.K}", default_pen)) if model.ctc else 0.0
    row = {"blank_pen": pen}
    for k, drafts in draft_sets.items():
        hyp = refine(model, drafts, pen)
        st = stats(hyp)
        dl = np.array([score(st[ix]) - score(dstats[k][ix]) for ix in boot])
        row[k] = {"refined_bleu": round(score(st), 2), "gain": round(score(st) - score(dstats[k]), 2),
                  "gain_ci95": [round(float(np.percentile(dl, 2.5)), 2), round(float(np.percentile(dl, 97.5)), 2)],
                  "copy_rate": round(float(np.mean([a == list(b) for a, b in zip(hyp, drafts)])), 4)}
        print(r, k, row[k], flush=True)
    res["refiners"][r] = row
os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
json.dump(res, open(os.path.join(ROOT, "results", f"{args.out}.json"), "w"), indent=1)
