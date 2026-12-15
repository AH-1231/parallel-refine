"""Seq2seq Transformer (drafter / strong AR) and the weight-shared bidirectional latent refiner."""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

PAD, UNK, BOS, EOS = 0, 1, 2, 3


def sinusoid(n, d, device):
    pos = torch.arange(n, device=device, dtype=torch.float32)[:, None]
    i = torch.arange(0, d, 2, device=device, dtype=torch.float32)
    ang = pos / (10000 ** (i / d))
    pe = torch.zeros(n, d, device=device)
    pe[:, 0::2], pe[:, 1::2] = ang.sin(), ang.cos()
    return pe


class MHA(nn.Module):
    def __init__(self, d, h, drop):
        super().__init__()
        self.h, self.drop = h, drop
        self.q, self.kv, self.o = nn.Linear(d, d), nn.Linear(d, 2 * d), nn.Linear(d, d)

    def forward(self, x, mem=None, mask=None, causal=False, cache=None):
        B, T, d = x.shape
        q = self.q(x).view(B, T, self.h, -1).transpose(1, 2)
        if cache is not None and mem is not None and "k" in cache:
            k, v = cache["k"], cache["v"]  # static cross-attention cache
        else:
            src = x if mem is None else mem
            k, v = self.kv(src).view(B, src.size(1), 2, self.h, -1).permute(2, 0, 3, 1, 4)
            if cache is not None:
                if mem is None and "k" in cache:
                    k, v = torch.cat([cache["k"], k], 2), torch.cat([cache["v"], v], 2)
                cache["k"], cache["v"] = k, v
        out = F.scaled_dot_product_attention(
            q, k, v, attn_mask=mask, dropout_p=self.drop if self.training else 0.0, is_causal=causal)
        return self.o(out.transpose(1, 2).reshape(B, T, d))


class Block(nn.Module):
    def __init__(self, d, h, ff, drop, cross, attn_drop=None, act_drop=None):
        super().__init__()
        attn_drop = drop if attn_drop is None else attn_drop
        act_drop = drop if act_drop is None else act_drop
        self.ln1, self.sa = nn.LayerNorm(d), MHA(d, h, attn_drop)
        self.cross = cross
        if cross:
            self.ln2, self.ca = nn.LayerNorm(d), MHA(d, h, attn_drop)
        self.ln3 = nn.LayerNorm(d)
        self.ff = nn.Sequential(nn.Linear(d, ff), nn.ReLU(), nn.Dropout(act_drop), nn.Linear(ff, d))
        self.drop = nn.Dropout(drop)

    def forward(self, x, self_mask=None, causal=False, mem=None, mem_mask=None, cache=None):
        x = x + self.drop(self.sa(self.ln1(x), mask=self_mask, causal=causal,
                                  cache=None if cache is None else cache.setdefault("sa", {})))
        if self.cross:
            x = x + self.drop(self.ca(self.ln2(x), mem=mem, mask=mem_mask,
                                      cache=None if cache is None else cache.setdefault("ca", {})))
        return x + self.drop(self.ff(self.ln3(x)))


class Seq2Seq(nn.Module):
    def __init__(self, V, d=512, h=4, ff=1024, enc_layers=6, dec_layers=6, drop=0.3, attn_drop=None, act_drop=None):
        super().__init__()
        self.d = d
        self.emb = nn.Embedding(V, d, padding_idx=PAD)
        nn.init.normal_(self.emb.weight, 0, d ** -0.5)
        kw = dict(attn_drop=attn_drop, act_drop=act_drop)
        self.enc = nn.ModuleList([Block(d, h, ff, drop, False, **kw) for _ in range(enc_layers)])
        self.dec = nn.ModuleList([Block(d, h, ff, drop, True, **kw) for _ in range(dec_layers)])
        self.enc_ln, self.dec_ln = nn.LayerNorm(d), nn.LayerNorm(d)
        self.drop = nn.Dropout(drop)

    def embed(self, ids, start=0):
        pe = sinusoid(start + ids.size(1), self.d, ids.device)[start:]
        return self.drop(self.emb(ids) * math.sqrt(self.d) + pe)

    def encode(self, src):
        m = src.ne(PAD)
        x = self.embed(src)
        for b in self.enc:
            x = b(x, self_mask=m[:, None, None, :])
        return self.enc_ln(x), m

    def decode_hidden(self, ys_in, mem, mmask, cache=None, start=0):
        x = self.embed(ys_in, start)
        for i, b in enumerate(self.dec):
            x = b(x, causal=cache is None, mem=mem, mem_mask=mmask[:, None, None, :],
                  cache=None if cache is None else cache[i])
        return self.dec_ln(x)

    def logits(self, h):
        return h @ self.emb.weight.t()

    def forward(self, src, ys_in):
        mem, m = self.encode(src)
        return self.logits(self.decode_hidden(ys_in, mem, m))


def _limits(src, a=1.2, b=10):
    return (src.ne(PAD).sum(1).float() * a + b).long()


def _encode(model, src, draft):
    return model.encode(src) if draft is None else model.encode(src, draft)


@torch.no_grad()
def greedy(model, src, draft=None):
    mem, m = _encode(model, src, draft)
    B = src.size(0)
    lim = _limits(src)
    cache = [{} for _ in model.dec]
    y = torch.full((B, 1), BOS, dtype=torch.long, device=src.device)
    done = torch.zeros(B, dtype=torch.bool, device=src.device)
    out = []
    for t in range(int(lim.max())):
        h = model.decode_hidden(y, mem, m, cache, start=t)
        nxt = model.logits(h[:, -1]).argmax(-1)
        nxt = torch.where(t + 1 >= lim, torch.full_like(nxt, EOS), nxt)
        nxt = torch.where(done, torch.full_like(nxt, PAD), nxt)
        out.append(nxt)
        done |= nxt.eq(EOS)
        y = nxt[:, None]
        if done.all():
            break
    return torch.stack(out, 1)  # tokens incl. EOS, PAD afterwards


@torch.no_grad()
def beam_search(model, src, beam=5, lenpen=1.0, draft=None):
    mem, m = _encode(model, src, draft)
    B, dev = src.size(0), src.device
    lim = _limits(src)
    mem, m = mem.repeat_interleave(beam, 0), m.repeat_interleave(beam, 0)
    cache = [{} for _ in model.dec]
    y = torch.full((B * beam, 1), BOS, dtype=torch.long, device=dev)
    hist = torch.zeros(B * beam, 0, dtype=torch.long, device=dev)
    scores = torch.zeros(B, beam, device=dev)
    scores[:, 1:] = float("-inf")
    fin = [[] for _ in range(B)]
    done = torch.zeros(B, dtype=torch.bool, device=dev)
    for t in range(int(lim.max())):
        h = model.decode_hidden(y, mem, m, cache, start=t)
        lp = F.log_softmax(model.logits(h[:, -1]).float(), -1)
        V = lp.size(-1)
        force = (t + 1 >= lim).repeat_interleave(beam)
        if force.any():
            fi = force.nonzero().squeeze(1)
            keep = lp[fi, EOS].clone()
            lp[fi] = float("-inf")
            lp[fi, EOS] = keep
        cand = (scores.view(-1, 1) + lp).view(B, beam * V)
        top, idx = cand.topk(2 * beam, 1)
        bidx, tok = idx // V, idx % V
        is_eos = tok.eq(EOS)
        # record finished hypotheses among the top-`beam` candidates
        ee = (is_eos & (torch.arange(2 * beam, device=dev) < beam)[None] & ~done[:, None] & top.gt(float("-inf")))
        if ee.any():
            for bi, ci in ee.nonzero().tolist():
                row = bi * beam + int(bidx[bi, ci])
                seq = hist[row].tolist() + [EOS]
                fin[bi].append((float(top[bi, ci]) / (len(seq) ** lenpen), seq))
        for bi in range(B):
            if not done[bi] and len(fin[bi]) >= beam:
                done[bi] = True
        if done.all():
            break
        sel, pos = top.masked_fill(is_eos, float("-inf")).topk(beam, 1)
        nb, nt = bidx.gather(1, pos), tok.gather(1, pos)
        rows = (torch.arange(B, device=dev)[:, None] * beam + nb).view(-1)
        scores = sel
        hist = torch.cat([hist[rows], nt.view(-1, 1)], 1)
        for c in cache:
            c["sa"]["k"], c["sa"]["v"] = c["sa"]["k"][rows], c["sa"]["v"][rows]
        y = nt.view(-1, 1)
    best = []
    for bi in range(B):
        if fin[bi]:
            best.append(max(fin[bi], key=lambda z: z[0])[1])
        else:
            best.append(hist[bi * beam].tolist() + [EOS])
    L = max(len(s) for s in best)
    out = torch.full((B, L), PAD, dtype=torch.long, device=dev)
    for i, s in enumerate(best):
        out[i, :len(s)] = torch.tensor(s, device=dev)
    return out


class Rewriter(Seq2Seq):
    """AR rewriter baseline (deliberation-style) that reads the draft as tokens, like the token refiner.

    Source and draft are embedded separately (each with its own positions from 0, plus a segment
    embedding), concatenated, and encoded jointly, so encoder self-attention can align draft to source.
    The AR decoder cross-attends to the joint memory. Decoded with greedy / beam_search(..., draft=draft).
    """

    def __init__(self, V, **kw):
        super().__init__(V, **kw)
        self.seg = nn.Parameter(torch.zeros(2, self.d))

    def encode(self, src, draft=None):
        assert draft is not None, "Rewriter needs a draft"
        m = torch.cat([src.ne(PAD), draft.ne(PAD)], 1)
        x = torch.cat([self.embed(src) + self.seg[0], self.embed(draft) + self.seg[1]], 1)
        for b in self.enc:
            x = b(x, self_mask=m[:, None, None, :])
        return self.enc_ln(x), m

    def forward(self, src, ys_in, draft=None):
        mem, m = self.encode(src, draft)
        return self.logits(self.decode_hidden(ys_in, mem, m))


def build_ar(cfg, arch="seq2seq"):
    return (Rewriter if arch == "rewriter" else Seq2Seq)(**cfg)


class Refiner(nn.Module):
    """Continuous latent refinement of a complete draft.

    draft_input="tokens" (v3, default for new runs): the refiner is decoupled from any drafter.
        source: own token embedding + `src_layers` bidirectional encoder layers;
        z0[j] = emb(draft token j), so canvas slot j holds draft token y_j itself (incl. the draft EOS).
        forward(src_ids, src_mask, draft_ids_on_canvas, dmask, cmask, K)  -- see token_inputs().
    draft_input="hidden" (pilot v1/v2, kept as an ablation):
        source: frozen drafter encoder output -> per-fold projection -> `src_layers` adapter layers;
        z0[j] = proj_fold(h_j), h_j = drafter final-layer decoder state computed from (BOS, y_<j), i.e. the
        state that *emitted* y_j (it predicts y_j; it never saw y_j as input).
        forward(mem, mem_mask, drafter_states, dmask, cmask, K, fold)  -- see drafter_states().
    In both modes slots beyond the draft's EOS (canvas slack) get a learned blank vector. Each round:
        z <- Blocks(Inject([z ; z0]))     (Blocks shared across rounds, bidirectional self-attn,
                                           cross-attn to the source)
    Only the final round is decoded, position-wise, by a parallel head.
    """

    def __init__(self, V, d_draft, d=512, h=4, ff=1024, layers=2, src_layers=2, drop=0.1,
                 n_folds=2, causal=False, no_draft=False, ctc=False, upsample=1, draft_input="hidden"):
        super().__init__()
        assert draft_input in ("hidden", "tokens")
        self.d, self.causal, self.no_draft = d, causal, no_draft
        self.ctc, self.r, self.draft_input = ctc, upsample, draft_input
        self.copy_emb = nn.Parameter(torch.randn(upsample, d) * 0.02)
        if draft_input == "tokens":  # shared by source and draft tokens (joint BPE vocabulary)
            self.tok_emb = nn.Embedding(V, d)
            nn.init.normal_(self.tok_emb.weight, 0, d ** -0.5)
            self.emb_drop = nn.Dropout(drop)
        else:
            self.proj = nn.ModuleList([nn.Linear(d_draft, d) for _ in range(n_folds)])
            self.src_proj = nn.ModuleList([nn.Linear(d_draft, d) for _ in range(n_folds)])
        self.src_blocks = nn.ModuleList([Block(d, h, ff, drop, False) for _ in range(src_layers)])
        self.src_ln = nn.LayerNorm(d)
        self.blank = nn.Parameter(torch.randn(d) * 0.02)
        self.inject = nn.Linear(2 * d, d)
        self.blocks = nn.ModuleList([Block(d, h, ff, drop, True) for _ in range(layers)])
        self.ln_out = nn.LayerNorm(d)
        self.out = nn.Linear(d, V)

    def embed_tok(self, ids):
        return self.tok_emb(ids) * math.sqrt(self.d)

    def forward(self, mem, mmask, dstate, dmask, cmask, K, fold=0, return_all=False):
        mm = mmask[:, None, None, :]
        tokens = self.draft_input == "tokens"
        if tokens:  # mem = source token ids
            src = self.emb_drop(self.embed_tok(mem) + sinusoid(mem.size(1), self.d, mem.device))
        else:
            src = self.src_proj[fold](mem)
        for b in self.src_blocks:
            src = b(src, self_mask=mm)
        src = self.src_ln(src)
        B, C = cmask.shape
        if self.no_draft:
            z0 = self.blank.expand(B, C, self.d)
        else:
            d0 = self.embed_tok(dstate) if tokens else self.proj[fold](dstate)
            z0 = torch.where(dmask[..., None], d0.to(self.blank.dtype), self.blank)
        if self.r > 1:  # each draft slot -> r canvas slots (CTC needs room for insertions)
            z0 = (z0[:, :, None, :] + self.copy_emb[None, None]).reshape(B, C * self.r, self.d)
            cmask = self.canvas_mask(cmask)
            C = C * self.r
        z0 = z0 + sinusoid(C, self.d, z0.device)
        smask = cmask[:, None, None, :]
        if self.causal:
            smask = smask & torch.ones(C, C, dtype=torch.bool, device=z0.device).tril()[None, None]
        z, states = z0, []
        for _ in range(K):
            z = self.inject(torch.cat([z, z0], -1))
            for b in self.blocks:
                z = b(z, self_mask=smask, mem=src, mem_mask=mm)
            states.append(z)
        logits = self.out(self.ln_out(z))
        return (logits, states) if return_all else logits

    def canvas_mask(self, cmask):
        return cmask.repeat_interleave(self.r, 1) if self.r > 1 else cmask

    def decode(self, logits, cmask):
        if not self.ctc:
            return refine_decode(logits, cmask)
        pred = logits.argmax(-1).masked_fill(~self.canvas_mask(cmask), PAD).tolist()
        out = []
        for row in pred:
            s, prev = [], None
            for t in row:
                if t != prev and t not in (PAD, EOS):  # PAD is the CTC blank
                    s.append(t)
                prev = t
            out.append(s)
        return out


def canvas_from_drafts(draft):
    """draft: (B, L) tokens incl. EOS, PAD after. Returns decoder inputs, draft mask, canvas mask."""
    B = draft.size(0)
    dlen = draft.ne(PAD).sum(1)
    slack = torch.clamp((dlen.float() * 0.15).ceil().long(), min=3)
    clen = dlen + slack
    C = int(clen.max())
    ar = torch.arange(C, device=draft.device)[None]
    cmask = ar < clen[:, None]
    dmask = ar < dlen[:, None]
    ys_in = torch.cat([torch.full((B, 1), BOS, dtype=torch.long, device=draft.device), draft], 1)[:, :C]
    if ys_in.size(1) < C:
        ys_in = F.pad(ys_in, (0, C - ys_in.size(1)), value=PAD)
    return ys_in, dmask, cmask


@torch.no_grad()
def drafter_states(drafter, src, draft):
    mem, m = drafter.encode(src)
    ys_in, dmask, cmask = canvas_from_drafts(draft)
    h = drafter.decode_hidden(ys_in, mem, m)  # state at j emitted draft token j
    return mem, m, h, dmask, cmask


def token_inputs(src, draft):
    """Refiner inputs for draft_input="tokens": (src ids, src mask, draft ids on canvas, dmask, cmask).
    Canvas slot j holds draft token j (no BOS shift, unlike drafter_states)."""
    _, dmask, cmask = canvas_from_drafts(draft)
    C = cmask.size(1)
    dtok = F.pad(draft, (0, max(0, C - draft.size(1))), value=PAD)[:, :C]
    return src, src.ne(PAD), dtok, dmask, cmask


def refiner_inputs(refiner, drafter, src, draft):
    """Dispatch on the refiner's input type; `drafter` is only used (and only needed) for "hidden"."""
    if refiner.draft_input == "tokens":
        return token_inputs(src, draft)
    return drafter_states(drafter, src, draft)


def refine_decode(logits, cmask):
    pred = logits.argmax(-1).masked_fill(~cmask, PAD)
    out = []
    for row in pred.tolist():
        s = []
        for t in row:
            if t == EOS:
                break
            if t != PAD:
                s.append(t)
        out.append(s)
    return out
