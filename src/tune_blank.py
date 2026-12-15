"""Tune a CTC blank-logit penalty on valid (decoding-only fix for CTC under-generation), apply to test."""
import argparse, json, os
import torch
import sacrebleu
from model import Seq2Seq, Refiner, refiner_inputs, PAD
from data import load_split, pad, token_batches, sp, detok, ROOT

p = argparse.ArgumentParser()
p.add_argument("--drafter", default="drafterA2", help="only used by draft_input=hidden refiners")
p.add_argument("--drafts", default="drafts_v2.pt")
p.add_argument("--refiners", default="ctc_bi,ctc_causal,ctc_nodraft,ctc_unshared8")
p.add_argument("--pens", default="0,0.5,1,1.5,2,2.5,3,4,5,6")
p.add_argument("--out", default="blank_tuning_v2")
args = p.parse_args()
dev = "cuda"
amp = dict(device_type="cuda", dtype=torch.bfloat16)
s = sp()
pens = [float(x) for x in args.pens.split(",")]
D = torch.load(os.path.join(ROOT, "data", args.drafts))
ck = torch.load(os.path.join(ROOT, "ckpt", args.drafter, "best.pt"), map_location=dev)
drafter = Seq2Seq(**ck["cfg"]).to(dev).eval(); drafter.load_state_dict(ck["state"])
splits = {"valid": (load_split("valid"), D["valid_greedy"]), "test": (load_split("test"), D["test_greedy"])}


def decode_all(model, K, split):
    d, drafts = splits[split]
    ids = list(range(len(drafts)))
    lens = {i: max(len(d["src"][i]), len(drafts[i])) + 8 for i in ids}
    outs = {pn: {} for pn in pens}
    with torch.no_grad(), torch.autocast(**amp):
        for b in token_batches(ids, lens, 8192, shuffle=False):
            mem, m, h, dmask, cmask = refiner_inputs(model, drafter, pad([d["src"][i] for i in b]).to(dev),
                                                     pad([drafts[i] for i in b]).to(dev))
            lo = model(mem, m, h, dmask, cmask, K, 0).float()
            for pn in pens:
                l2 = lo.clone(); l2[..., PAD] -= pn
                for i, o in zip(b, model.decode(l2, cmask)):
                    outs[pn][i] = o
    refs = [d["ref"][i] for i in ids]
    res = {}
    for pn in pens:
        hyp = detok(s, [outs[pn][i] for i in ids])
        bl = sacrebleu.corpus_bleu(hyp, [refs])
        res[pn] = {"bleu": round(bl.score, 2), "chrf": round(sacrebleu.corpus_chrf(hyp, [refs]).score, 2),
                   "len_ratio": round(bl.sys_len / bl.ref_len, 3), "hyp": hyp}
    return res


summary = {}
for r in args.refiners.split(","):
    c = torch.load(os.path.join(ROOT, "ckpt", r, "best.pt"), map_location=dev)
    model = Refiner(**c["cfg"]).to(dev).eval(); model.load_state_dict(c["state"])
    Ks = [1] if c["args"]["Ks"] == "1" else [1, 2, 4, 8, 16]
    for K in Ks:
        va = decode_all(model, K, "valid")
        best = max(pens, key=lambda pn: va[pn]["bleu"])
        te = decode_all(model, K, "test")
        key = f"{r}_K{K}"
        summary[key] = {"best_pen": best,
                        "valid": {str(pn): {k: v for k, v in va[pn].items() if k != "hyp"} for pn in pens},
                        "test_at_best": {k: v for k, v in te[best].items() if k != "hyp"},
                        "test_pen0": {k: v for k, v in te[0.0].items() if k != "hyp"}}
        with open(os.path.join(ROOT, "results", f"{args.out}.{key}.txt"), "w") as f:
            f.write("\n".join(te[best]["hyp"]) + "\n")
        print(key, "best pen", best, "valid", va[best]["bleu"], "test", summary[key]["test_at_best"], flush=True)
json.dump(summary, open(os.path.join(ROOT, "results", f"{args.out}.json"), "w"), indent=1)
