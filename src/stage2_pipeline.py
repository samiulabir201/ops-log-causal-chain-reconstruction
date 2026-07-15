# =====================================================================================
# Stage 2 — Fine-tuned LM encoders + biaffine parsing heads + probability-level ensemble
#
# Members: (1) ModernBERT-large, full fine-tune  (2) Qwen2.5-Coder-7B, LoRA
#          (3) v3 identity-free relational transformer (trains from scratch)
# Each member sees the incident as anonymized canonical text (identity-free by
# construction) and produces per-event vectors -> shared-head architecture
# (biaffine parent+NULL, root+UNKNOWN, concurrent). Probabilities are blended with
# weights tuned on OOF against the group-robust PROXY-FINAL, then decoded once.
#
# Modes (env STAGE2_MODE): dryrun | train (Colab: FT + HF push + prob dumps) | infer
# (submission env: download tuned checkpoints from HF, no training of LMs).
# =====================================================================================
import os, re, json, math, time, gc, collections, itertools, warnings
import numpy as np
import pandas as pd
import torch, torch.nn as nn
import torch.nn.functional as Fn
from sklearn.model_selection import GroupKFold
import lightgbm as lgb

warnings.filterwarnings('ignore')
T_START = time.time()
DEV = 'cuda' if torch.cuda.is_available() else 'cpu'
DATA = './dataset/public'
OUT = './working/submission.csv'
MODE = os.environ.get('STAGE2_MODE', 'dryrun')       # dryrun | train | infer
HF_USER = os.environ.get('HF_USER', '')              # for pushes in train mode
DUMP_DIR = os.environ.get('DUMP_DIR', './working')   # OOF/test prob dumps
MBERT_ID = os.environ.get('MBERT_ID', 'answerdotai/ModernBERT-large')
CODER_ID = os.environ.get('CODER_ID', 'Qwen/Qwen2.5-Coder-7B')
MBERT_TUNED = os.environ.get('MBERT_TUNED', '')      # HF repo of tuned checkpoint (infer)
CODER_TUNED = os.environ.get('CODER_TUNED', '')      # HF repo of LoRA adapter (infer)

SEEDS_V3 = [0, 1, 2]
EPOCHS_V3 = 16
N_FOLDS = 4
DT_LO, DT_HI = -300, 500
SEV = {'INFO': 0, 'WARN': 1, 'ERR': 2, 'CRIT': 3}

def log(msg):
    print('[%6.0fs] %s' % (time.time() - T_START, msg), flush=True)

# ============================== 1. unified parser + anonymized rendering ==============================
def parse_line(raw):
    raw = raw.strip()
    sp = raw.split(' ', 3)
    body = sp[3] if len(sp) > 3 else ''
    if body.startswith('{'):
        try: j = json.loads(body)
        except Exception: j = {}
        return dict(d=3, op=j.get('mark'), state=j.get('gate'), ref=j.get('ref'),
                    code=str(j.get('sig')) if j.get('sig') is not None else None, span=j.get('span'))
    if '|' in body:
        parts = body.split('|')
        op, state = (parts[1].split('/') + [None])[:2] if len(parts) > 1 else (None, None)
        kv = {}
        for p in parts[2:]:
            if '=' in p:
                k, v = p.split('=', 1); kv[k] = v
        return dict(d=2, op=op, state=state, ref=kv.get('u'), code=kv.get('m'), span=kv.get('x'))
    kv = {m.group(1): m.group(2) for m in re.finditer(r'(\w+)=([\w\-]+)', body)}
    if 'op' in kv:
        return dict(d=0, op=kv.get('op'), state=kv.get('state'), ref=kv.get('ref'),
                    code=kv.get('code'), span=kv.get('span'))
    first = (body.split() or [''])[0]
    if first.endswith(':'):
        words = [w for w in body.split(':', 1)[1].split() if '=' not in w]
        return dict(d=1, op=words[0] if words else None, state=words[1] if len(words) > 1 else None,
                    ref=kv.get('link'), code=kv.get('rc'), span=kv.get('span'))
    return dict(d=4, op=None, state=None, ref=None, code=None, span=None)

def norm(v):
    return v if v not in (None, '-', '') else None

def render_incident_text(ev, F):
    """Identity-free canonical text: svc/ref/code/span anonymized to within-incident
    indices so cross-line coreference is visible; op/state/sev kept verbatim
    (they transfer 100% train->test)."""
    def indexer():
        d = {}
        def get(v):
            if v is None: return '-'
            if v not in d: d[v] = len(d)
            return str(d[v])
        return get
    svc_i, ref_i, code_i, span_i = indexer(), indexer(), indexer(), indexer()
    lines = []
    for e, f in zip(ev, F):
        lines.append('t%04d %s svc=S%s op=%s st=%s ref=R%s code=C%s span=P%s' % (
            e['ts_ms'] // 100, e['severity'], svc_i(e['service_code']),
            f['op'] or '-', f['state'] or '-', ref_i(norm(f['ref'])),
            code_i(norm(f['code'])), span_i(norm(f['span']))))
    return lines

# ============================== 2. data + incident tensors (v3-compatible) ==============================
train_df = pd.read_csv(f'{DATA}/train.csv')
test_df = pd.read_csv(f'{DATA}/test.csv')
log(f'train {train_df.shape} test {test_df.shape}')

op_vocab, st_vocab = {None: 0}, {None: 0}
for _, row in train_df.iterrows():
    for e in json.loads(row.events_json):
        f = parse_line(e['raw_line'])
        for v, voc in ((f['op'], op_vocab), (f['state'], st_vocab)):
            if v not in voc: voc[v] = len(voc)
log(f'vocab: {len(op_vocab)} ops, {len(st_vocab)} states')

N_EVF = 14
N_PF = 24

class Incident:
    pass

def build_incident(row, labeled):
    ev = json.loads(row.events_json)
    ev.sort(key=lambda e: (e['ts_ms'], e['event_id']))
    n = len(ev)
    F = [parse_line(e['raw_line']) for e in ev]
    max_ts = max(e['ts_ms'] for e in ev)
    svc_cnt = collections.Counter(e['service_code'] for e in ev)
    tpl_cnt = collections.Counter(e['template_id'] for e in ev)
    ts_cnt = collections.Counter(e['ts_ms'] for e in ev)
    ref_cnt = collections.Counter(norm(f['ref']) for f in F if norm(f['ref']))
    I = Incident()
    I.iid = row.id
    I.ids = [e['event_id'] for e in ev]
    I.ts = {e['event_id']: e['ts_ms'] for e in ev}
    I.lines = render_incident_text(ev, F)
    I.cat = np.array([[op_vocab.get(f['op'], 0), st_vocab.get(f['state'], 0),
                       SEV.get(e['severity'], 1), f['d']] for e, f in zip(ev, F)], np.int64)
    evf = np.zeros((n, N_EVF), np.float32)
    for i, (e, f) in enumerate(zip(ev, F)):
        evf[i, 0] = e['ts_ms'] / max(max_ts, 1)
        evf[i, 1] = e['ts_ms'] / 1000.0
        evf[i, 2] = math.log1p(n) / 4
        evf[i, 3] = svc_cnt[e['service_code']] / n
        evf[i, 4] = tpl_cnt[e['template_id']] / n
        evf[i, 5] = ts_cnt[e['ts_ms']] / n
        evf[i, 6] = 1 if e['ts_ms'] == 0 else 0
        evf[i, 7] = 1 if e['ts_ms'] == max_ts else 0
        evf[i, 8] = 1 if norm(f['ref']) else 0
        evf[i, 9] = ref_cnt[norm(f['ref'])] / n if norm(f['ref']) else 0
        evf[i, 10] = 1 if norm(f['code']) else 0
        evf[i, 11] = (i + 1) / n
        evf[i, 12] = 1 if e['service_code'] in str(row.fleet_hint) else 0
    I.evf = evf
    pf = np.zeros((n, n, N_PF), np.float32)
    mask = np.zeros((n, n), np.float32)
    cmask = np.zeros((n, n), np.float32)
    for a in range(n):
        for b in range(n):
            if a == b: continue
            ea, eb = ev[a], ev[b]; fa, fb = F[a], F[b]
            dt = eb['ts_ms'] - ea['ts_ms']
            if a < b and abs(dt) <= 400: cmask[a, b] = 1
            if not (DT_LO <= dt <= DT_HI): continue
            mask[a, b] = 1
            x = pf[a, b]
            for bi, bv in enumerate([-300, -200, -100, 0, 100, 200, 300, 400, 500]):
                if dt == bv: x[bi] = 1
            x[9] = dt / 500.0
            x[10] = int(dt < 0)
            x[11] = int(ea['service_code'] == eb['service_code'])
            x[12] = int(ea['template_id'] == eb['template_id'])
            ra, rb = norm(fa['ref']), norm(fb['ref'])
            x[13] = int(ra is not None and ra == rb)
            ca, cb = norm(fa['code']), norm(fb['code'])
            x[14] = int(ca is not None and ca == cb)
            x[15] = int(norm(fa['op']) is not None and fa['op'] == fb['op'])
            x[16] = int(norm(fa['state']) is not None and fa['state'] == fb['state'])
            sa, sb = norm(fa['span']) or '', norm(fb['span']) or ''
            pl = 0
            for c1, c2 in zip(sa, sb):
                if c1 == c2: pl += 1
                else: break
            x[17] = pl / 6.0
            x[18] = SEV.get(ea['severity'], 1) / 3.0
            x[19] = SEV.get(eb['severity'], 1) / 3.0
            x[20] = (SEV.get(ea['severity'], 1) - SEV.get(eb['severity'], 1)) / 3.0
            x[21] = int(fa['d'] == fb['d'])
            x[22] = int(ra is not None and rb is not None and ra != rb)
            x[23] = abs(dt) / 500.0
    I.pf = pf; I.mask = mask; I.cmask = cmask
    I.lab = None; I.cohorts = None
    if labeled:
        edges = json.loads(row.causal_edges_json)
        idx = {eid: i for i, eid in enumerate(I.ids)}
        lab = np.zeros((n, n), np.float32)
        for p, c in edges: lab[idx[p], idx[c]] = 1
        conc = np.zeros((n, n), np.float32)
        for a, b in json.loads(row.concurrent_pairs_json):
            ia, ib = idx[a], idx[b]
            if ia > ib: ia, ib = ib, ia
            conc[ia, ib] = 1
        I.lab = lab; I.conc_lab = conc
        I.true_edges = edges
        I.root = row.root_cause_id
        I.conc = json.loads(row.concurrent_pairs_json)
        I.root_idx = idx[int(row.root_cause_id)] if row.root_cause_id != 'UNKNOWN' else -1
        ind = collections.Counter(); outd = collections.Counter()
        adjs = collections.defaultdict(list)
        for p, c in edges: ind[c] += 1; outd[p] += 1; adjs[p].append(c)
        def depth(sr, seen):
            best = 0
            for v in adjs[sr]:
                if v not in seen: best = max(best, 1 + depth(v, seen | {v}))
            return best
        srcs = [x for x in set(p for p, _ in edges) if ind[x] == 0]
        dep = max((depth(x, {x}) for x in srcs), default=0)
        nts = len({e['ts_ms'] for e in ev})
        topo = ('empty' if not edges else
                'diamond' if sum(1 for v in ind.values() if v == 2) >= 2 else
                'dense' if len(edges) >= 0.8 * n else
                'deep' if dep >= 7 else
                'star' if outd and max(outd.values()) >= max(3, 0.7 * len(edges)) else
                'huge' if n >= 25 else 'tree')
        amb = ('ts_flat' if nts <= 2 else
               'ts_heavy' if 1 - nts / n >= 0.72 else
               'dup_heavy' if sum(v for v in tpl_cnt.values() if v > 1) / n >= 0.6 else 'normal')
        ds = set(I.cat[:, 3].tolist())
        dia = 'mix' if len(ds) > 1 else 'ABCDE'[list(ds)[0]]
        I.cohorts = dict(topo=topo, amb=amb, dia=dia)
    return I

log('building incidents...')
train_incs = [build_incident(r, True) for _, r in train_df.iterrows()]
test_incs = [build_incident(r, False) for _, r in test_df.iterrows()]
log('incidents built')

def inc_weight(I):
    if getattr(I, 'pseudo', False): return 0.5
    if I.cohorts is None: return 1.0
    w = 1.0
    if I.cohorts['topo'] in ('empty', 'diamond', 'dense'): w += 0.7
    if I.cohorts['topo'] in ('deep', 'huge'): w += 0.7
    if I.cohorts['amb'] in ('ts_flat', 'ts_heavy'): w += 1.0
    return w

# ============================== 3. shared parsing heads ==============================
class Heads(nn.Module):
    """Consumes per-event vectors (any encoder) + engineered pair features."""
    def __init__(self, d_in, D=256):
        super().__init__()
        self.D = D
        self.proj = nn.Sequential(nn.Linear(d_in + N_EVF, D), nn.GELU(), nn.LayerNorm(D))
        self.head_p = nn.Linear(D, D); self.head_c = nn.Linear(D, D)
        self.bil = nn.Parameter(torch.zeros(D, D))
        self.pmlp = nn.Sequential(nn.Linear(N_PF + 2 * D, 160), nn.GELU(), nn.Dropout(0.1), nn.Linear(160, 1))
        self.null_logit = nn.Sequential(nn.Linear(D, 64), nn.GELU(), nn.Linear(64, 1))
        self.root_head = nn.Sequential(nn.Linear(D, 64), nn.GELU(), nn.Linear(64, 1))
        self.conc_mlp = nn.Sequential(nn.Linear(N_PF + 2 * D, 160), nn.GELU(), nn.Dropout(0.1), nn.Linear(160, 1))
    def forward(self, ev_vec, evf, pf, pad):
        x = self.proj(torch.cat([ev_vec, evf], -1))
        hp = self.head_p(x); hc = self.head_c(x)
        bi = torch.einsum('bpd,de,bce->bpc', hp, self.bil, hc) / math.sqrt(self.D)
        B, N, _ = x.shape
        D = self.D
        pe = torch.cat([pf, hp.unsqueeze(2).expand(B, N, N, D), hc.unsqueeze(1).expand(B, N, N, D)], -1)
        logit = bi + self.pmlp(pe).squeeze(-1)
        nullog = self.null_logit(x).squeeze(-1)
        rootlog = self.root_head(x).squeeze(-1)
        hs = hp + hc
        ce = torch.cat([pf, hs.unsqueeze(2).expand(B, N, N, D), hs.unsqueeze(1).expand(B, N, N, D)], -1)
        conclog = self.conc_mlp(ce).squeeze(-1)
        conclog = (conclog + conclog.transpose(1, 2)) / 2
        return logit, nullog, rootlog, conclog

def heads_loss(outs, batch_t, iw):
    logit, nullog, rootlog, conclog = outs
    mask, cmask, lab, conc, pad, rt = batch_t
    w = mask * (1 + 9 * lab) * iw[:, None, None]
    l_bce = (Fn.binary_cross_entropy_with_logits(logit, lab, reduction='none') * w).sum() / w.sum()
    neg = torch.finfo(logit.dtype).min
    cl = logit.masked_fill(mask == 0, neg)
    cl = torch.cat([cl, nullog.unsqueeze(1)], 1)
    tgt = lab.argmax(1)
    has_par = lab.sum(1) > 0
    tgt = torch.where(has_par, tgt, torch.full_like(tgt, cl.shape[1] - 1))
    ce = Fn.cross_entropy(cl.transpose(1, 2).reshape(-1, cl.shape[1]), tgt.reshape(-1), reduction='none')
    wpad = pad * iw[:, None]
    ce = (ce.reshape(tgt.shape) * wpad).sum() / wpad.sum()
    B_, N_ = rootlog.shape
    rl = torch.cat([rootlog.masked_fill(pad == 0, neg), torch.zeros(B_, 1, device=logit.device)], 1)
    rt2 = torch.where(rt < 0, torch.full_like(rt, N_), rt)
    l_root = (Fn.cross_entropy(rl, rt2, reduction='none') * iw).sum() / iw.sum()
    wc = cmask * (1 + 2 * conc) * iw[:, None, None]
    l_conc = (Fn.binary_cross_entropy_with_logits(conclog, conc, reduction='none') * wc).sum() / wc.clamp(min=1).sum()
    return l_bce + 0.5 * ce + 0.3 * l_root + 0.4 * l_conc

def outs_to_probs(outs, batch, pad, mask, cmask):
    logit, nullog, rootlog, conclog = outs
    neg = torch.finfo(logit.dtype).min
    cl = logit.masked_fill(mask == 0, neg)
    cl = torch.cat([cl, nullog.unsqueeze(1)], 1)
    soft = torch.softmax(cl, 1)
    rl = torch.cat([rootlog.masked_fill(pad == 0, neg), torch.zeros(len(batch), 1, device=logit.device)], 1)
    rsoft = torch.softmax(rl, 1)
    cprob = torch.sigmoid(conclog) * cmask
    eprob = torch.sigmoid(logit) * mask
    out = {}
    Nb = pad.shape[1]
    for j, I in enumerate(batch):
        n = len(I.ids)
        out[I.iid] = (soft[j].float().cpu().numpy()[list(range(n)) + [Nb], :n],
                      rsoft[j].float().cpu().numpy()[list(range(n)) + [Nb]],
                      cprob[j, :n, :n].float().cpu().numpy(),
                      eprob[j, :n, :n].float().cpu().numpy())
    return out

def make_batch_np(batch):
    B = len(batch); N = max(len(I.ids) for I in batch)
    evf = np.zeros((B, N, N_EVF), np.float32)
    pf = np.zeros((B, N, N, N_PF), np.float32)
    mask = np.zeros((B, N, N), np.float32)
    cmask = np.zeros((B, N, N), np.float32)
    lab = np.zeros((B, N, N), np.float32)
    conc = np.zeros((B, N, N), np.float32)
    pad = np.zeros((B, N), np.float32)
    rt = np.full((B,), -100, np.int64)
    cat = np.zeros((B, N, 4), np.int64)
    for i, I in enumerate(batch):
        n = len(I.ids)
        cat[i, :n] = I.cat; evf[i, :n] = I.evf; pf[i, :n, :n] = I.pf
        mask[i, :n, :n] = I.mask; cmask[i, :n, :n] = I.cmask; pad[i, :n] = 1
        if I.lab is not None:
            lab[i, :n, :n] = I.lab; conc[i, :n, :n] = I.conc_lab
            rt[i] = I.root_idx if I.root_idx >= 0 else -1
    return cat, evf, pf, mask, cmask, lab, conc, pad, rt

# ============================== 4. member A/B: fine-tuned LM encoders ==============================
class LMEventEncoder(nn.Module):
    """HF backbone over the anonymized incident text; per-event vector = mean pool
    of that line's tokens."""
    def __init__(self, backbone, tok, d_model):
        super().__init__()
        self.backbone = backbone
        self.tok = tok
        self.d_model = d_model
    def encode(self, batch, max_len=2048):
        texts = ['\n'.join(I.lines) for I in batch]
        enc = self.tok(texts, padding=True, truncation=True, max_length=max_len,
                       return_tensors='pt', return_offsets_mapping=True)
        offs = enc.pop('offset_mapping')
        enc = {k: v.to(self.backbone.device) for k, v in enc.items()}
        h = self.backbone(**enc).last_hidden_state          # B,L,dm
        B = len(batch); N = max(len(I.ids) for I in batch)
        ev_vec = torch.zeros(B, N, self.d_model, device=h.device, dtype=h.dtype)
        for j, I in enumerate(batch):
            text = texts[j]
            # line char ranges
            starts = [0]
            for ln in I.lines[:-1]:
                starts.append(starts[-1] + len(ln) + 1)
            ends = [s + len(ln) for s, ln in zip(starts, I.lines)]
            om = offs[j].tolist()
            line_of_tok = np.full(len(om), -1, np.int64)
            li = 0
            for t, (a, b) in enumerate(om):
                if a == b: continue
                while li < len(I.lines) - 1 and a >= starts[li + 1]:
                    li += 1
                if a >= starts[li] and a < ends[li] + 1:
                    line_of_tok[t] = li
            for li_ in range(len(I.lines)):
                sel = np.where(line_of_tok == li_)[0]
                if len(sel):
                    ev_vec[j, li_] = h[j, torch.as_tensor(sel, device=h.device)].mean(0)
        return ev_vec

def train_lm_member(name, make_backbone, tr_set, va_set, epochs, bs, lr_bb, lr_hd, accum=1):
    enc, d_model = make_backbone()
    heads = Heads(d_model).to(DEV)
    params = [
        {'params': [p for p in enc.backbone.parameters() if p.requires_grad], 'lr': lr_bb},
        {'params': heads.parameters(), 'lr': lr_hd},
    ]
    opt = torch.optim.AdamW(params, weight_decay=0.01)
    steps = epochs * math.ceil(len(tr_set) / (bs * accum))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, [lr_bb, lr_hd], steps, pct_start=0.1)
    for ep in range(epochs):
        enc.train(); heads.train()
        perm = np.random.permutation(len(tr_set))
        step = 0
        for i in range(0, len(perm), bs):
            b = [tr_set[j] for j in perm[i:i + bs]]
            cat, evf, pf, mask, cmask, lab, conc, pad, rt = make_batch_np(b)
            to = lambda x: torch.from_numpy(x).to(DEV)
            with torch.autocast('cuda', dtype=torch.bfloat16, enabled=DEV == 'cuda'):
                ev_vec = enc.encode(b)
                outs = heads(ev_vec.float(), to(evf), to(pf), to(pad))
                loss = heads_loss(outs, (to(mask), to(cmask), to(lab), to(conc), to(pad), to(rt)),
                                  torch.tensor([inc_weight(I) for I in b], device=DEV)) / accum
            loss.backward()
            step += 1
            if step % accum == 0:
                torch.nn.utils.clip_grad_norm_([p for g in params for p in g['params']], 1.0)
                opt.step(); sched.step(); opt.zero_grad()
        log(f'  {name} epoch {ep} done')
    return enc, heads

@torch.no_grad()
def predict_lm(enc, heads, subset, bs=16):
    enc.eval(); heads.eval()
    out = {}
    for i in range(0, len(subset), bs):
        b = subset[i:i + bs]
        cat, evf, pf, mask, cmask, lab, conc, pad, rt = make_batch_np(b)
        to = lambda x: torch.from_numpy(x).to(DEV)
        with torch.autocast('cuda', dtype=torch.bfloat16, enabled=DEV == 'cuda'):
            ev_vec = enc.encode(b)
            outs = heads(ev_vec.float(), to(evf), to(pf), to(pad))
        out.update(outs_to_probs(outs, b, to(pad), to(mask), to(cmask)))
    return out

def make_mbert():
    from transformers import AutoTokenizer, AutoModel
    tok = AutoTokenizer.from_pretrained(MBERT_ID)
    bb = AutoModel.from_pretrained(MBERT_TUNED or MBERT_ID, torch_dtype=torch.bfloat16).to(DEV)
    return LMEventEncoder(bb, tok, bb.config.hidden_size), bb.config.hidden_size

def make_coder():
    from transformers import AutoTokenizer, AutoModel
    tok = AutoTokenizer.from_pretrained(CODER_ID)
    if tok.pad_token is None: tok.pad_token = tok.eos_token
    bb = AutoModel.from_pretrained(CODER_ID, torch_dtype=torch.bfloat16).to(DEV)
    if MODE == 'train':
        from peft import LoraConfig, get_peft_model
        cfg = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05,
                         target_modules=['q_proj', 'k_proj', 'v_proj', 'o_proj'])
        bb = get_peft_model(bb, cfg)
    elif CODER_TUNED:
        from peft import PeftModel
        bb = PeftModel.from_pretrained(bb, CODER_TUNED)
    bb.gradient_checkpointing_enable() if MODE == 'train' else None
    d = bb.config.hidden_size if hasattr(bb.config, 'hidden_size') else bb.base_model.config.hidden_size
    return LMEventEncoder(bb, tok, d), d

# ============================== 5. member C: v3 relational transformer ==============================
D3 = 192
class RelLayer(nn.Module):
    def __init__(self, D, H=8):
        super().__init__()
        self.D, self.H = D, H
        self.qkv = nn.Linear(D, 3 * D); self.out = nn.Linear(D, D)
        self.n1 = nn.LayerNorm(D); self.n2 = nn.LayerNorm(D)
        self.ff = nn.Sequential(nn.Linear(D, 4 * D), nn.GELU(), nn.Dropout(0.1), nn.Linear(4 * D, D))
        self.drop = nn.Dropout(0.1)
    def forward(self, x, bias, pad):
        B, N, _ = x.shape
        h = self.n1(x)
        q, k, v = self.qkv(h).chunk(3, -1)
        q = q.view(B, N, self.H, -1).transpose(1, 2)
        k = k.view(B, N, self.H, -1).transpose(1, 2)
        v = v.view(B, N, self.H, -1).transpose(1, 2)
        att = (q @ k.transpose(-1, -2)) / math.sqrt(self.D // self.H) + bias
        att = att.masked_fill(~pad.bool()[:, None, None, :], torch.finfo(att.dtype).min)
        att = att.softmax(-1)
        o = (att @ v).transpose(1, 2).reshape(B, N, self.D)
        x = x + self.drop(self.out(o))
        x = x + self.drop(self.ff(self.n2(x)))
        return x

class SymNet(nn.Module):
    def __init__(self, D=256):
        super().__init__()
        self.op_emb = nn.Embedding(len(op_vocab), 48)
        self.st_emb = nn.Embedding(len(st_vocab), 48)
        self.sev_emb = nn.Embedding(4, 8)
        self.d_emb = nn.Embedding(5, 8)
        self.proj = nn.Sequential(nn.Linear(48 + 48 + 8 + 8 + N_EVF, D), nn.GELU(), nn.LayerNorm(D))
        self.bias_mlp = nn.Sequential(nn.Linear(N_PF, 64), nn.GELU(), nn.Linear(64, 8))
        self.layers = nn.ModuleList(RelLayer(D) for _ in range(4))
        self.heads = Heads(D, D)
    def forward(self, cat, evf, pf, pfT, pad):
        e = torch.cat([self.op_emb(cat[..., 0]), self.st_emb(cat[..., 1]),
                       self.sev_emb(cat[..., 2]), self.d_emb(cat[..., 3]), evf], -1)
        x = self.proj(e)
        bias = self.bias_mlp(pf).permute(0, 3, 1, 2) + self.bias_mlp(pfT).permute(0, 3, 1, 2)
        for lyr in self.layers:
            x = lyr(x, bias, pad)
        return self.heads(x, evf, pf, pad)

def train_sym(tr_set, seed, epochs=EPOCHS_V3):
    torch.manual_seed(seed); np.random.seed(seed)
    model = SymNet().to(DEV)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    steps = epochs * ((len(tr_set) + 31) // 32)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 1e-3, steps, pct_start=0.15)
    for ep in range(epochs):
        model.train()
        perm = np.random.permutation(len(tr_set))
        for i in range(0, len(perm), 32):
            b = [tr_set[j] for j in perm[i:i + 32]]
            cat, evf, pf, mask, cmask, lab, conc, pad, rt = make_batch_np(b)
            to = lambda x: torch.from_numpy(x).to(DEV)
            pfT = to(np.swapaxes(pf, 1, 2).copy())
            outs = model(to(cat), to(evf), to(pf), pfT, to(pad))
            loss = heads_loss(outs, (to(mask), to(cmask), to(lab), to(conc), to(pad), to(rt)),
                              torch.tensor([inc_weight(I) for I in b], device=DEV))
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step()
    return model

@torch.no_grad()
def predict_sym(model, subset, bs=32):
    model.eval(); out = {}
    for i in range(0, len(subset), bs):
        b = subset[i:i + bs]
        cat, evf, pf, mask, cmask, lab, conc, pad, rt = make_batch_np(b)
        to = lambda x: torch.from_numpy(x).to(DEV)
        pfT = to(np.swapaxes(pf, 1, 2).copy())
        outs = model(to(cat), to(evf), to(pf), pfT, to(pad))
        out.update(outs_to_probs(outs, b, to(pad), to(mask), to(cmask)))
    return out

# ============================== 6. blend + decode + metric (v3 group-robust) ==============================
def blend(preds_list, weights, subset):
    out = {}
    for I in subset:
        parts = [p[I.iid] for p in preds_list]
        out[I.iid] = tuple(sum(w * part[k] for w, part in zip(weights, parts)) / sum(weights)
                           for k in range(4))
    return out

def transitive_pairs(edges, ids):
    adj = collections.defaultdict(list)
    for p, c in edges: adj[p].append(c)
    out = set()
    for s in ids:
        st = [s]; seen = set()
        while st:
            u = st.pop()
            for v in adj[u]:
                if v not in seen: seen.add(v); st.append(v); out.add((s, v))
    return out

def f1(pred, true):
    pred, true = set(pred), set(true)
    if not pred and not true: return 1.0
    if not pred or not true: return 0.0
    tp = len(pred & true)
    if tp == 0: return 0.0
    return 2 * tp / (len(pred) + len(true))

def decode(I, pred, thr_null=0.8, root_unk_thr=0.45, conc_thr=0.5, t_empty=0.0, t_p2=None):
    soft, rsoft, cprob, eprob = pred
    n = len(I.ids)
    cands = []
    for c in range(n):
        p = int(np.argmax(soft[:n, c]))
        if soft[p, c] > soft[n, c] * thr_null:
            cands.append((float(soft[p, c]), p, c))
    if not cands or max(pr for pr, _, _ in cands) < t_empty:
        cands = []
    cands.sort(reverse=True)
    if t_p2 is not None:
        extra = []
        for pr, p, c in cands:
            order = np.argsort(-eprob[:n, c])
            for p2 in order[:2]:
                if p2 != p and eprob[p2, c] >= t_p2:
                    extra.append((float(eprob[p2, c]), int(p2), c))
        cands = sorted(cands + extra, reverse=True)
    adj = collections.defaultdict(set)
    def reaches(a, b):
        st = [a]; seen = set()
        while st:
            u = st.pop()
            if u == b: return True
            for v in adj[u]:
                if v not in seen: seen.add(v); st.append(v)
        return False
    edges = []
    for pr, p, c in cands:
        if reaches(c, p): continue
        adj[p].add(c)
        edges.append([I.ids[p], I.ids[c]])
    eadj = collections.defaultdict(list); ind = collections.Counter(); innodes = set()
    for p, c in edges: eadj[p].append(c); ind[c] += 1; innodes.update((p, c))
    srcs = [x for x in innodes if ind[x] == 0]
    def ndesc(s):
        st = [s]; seen = set()
        while st:
            u = st.pop()
            for v in eadj[u]:
                if v not in seen: seen.add(v); st.append(v)
        return len(seen)
    if rsoft[n] > root_unk_thr or not srcs:
        root = 'UNKNOWN'
    else:
        root = max(srcs, key=lambda s: rsoft[I.ids.index(s)] + 0.001 * ndesc(s))
    reach = transitive_pairs(edges, I.ids)
    idx = {eid: i for i, eid in enumerate(I.ids)}
    cc = []
    for a, b in itertools.combinations(sorted(I.ids), 2):
        if (a, b) in reach or (b, a) in reach: continue
        pr = cprob[idx[a], idx[b]] + cprob[idx[b], idx[a]]
        if pr >= conc_thr:
            cc.append((float(pr), a, b))
    cc.sort(reverse=True)
    conc = [[a, b] for _, a, b in cc[:40]]
    return edges[:50], root, conc

def head_score(I, edges, root, conc):
    ef = f1({tuple(e) for e in edges}, {tuple(e) for e in I.true_edges})
    rs = 1.0 if str(root) == str(I.root) else 0.0
    cf = f1({frozenset(p) for p in conc}, {frozenset(p) for p in I.conc})
    os_ = f1(transitive_pairs(edges, I.ids), transitive_pairs(I.true_edges, I.ids))
    return 0.52 * ef + 0.22 * rs + 0.16 * cf + 0.08 * os_, ef, rs, cf, os_

def proxy_final_of(hs_arr):
    def cmin(axis):
        vals = []
        for g in set(I.cohorts[axis] for I in train_incs):
            m = hs_arr[[I.cohorts[axis] == g for I in train_incs]]
            if len(m) >= 30: vals.append(m.mean())
        return min(vals)
    return 0.70 * hs_arr.mean() + 0.12 * cmin('topo') + 0.10 * cmin('amb') + 0.08 * cmin('dia')

# ============================== 7. dryrun ==============================
if MODE == 'dryrun':
    log('DRYRUN: stub encoders, heads/blend/decode logic check')
    torch.manual_seed(0)
    class StubEnc(nn.Module):
        def __init__(self, d): super().__init__(); self.d = d; self.backbone = nn.Linear(1, 1)
        def encode(self, batch):
            B = len(batch); N = max(len(I.ids) for I in batch)
            g = torch.Generator().manual_seed(1)
            return torch.randn(B, N, self.d, generator=g).to(DEV)
        def train(self, m=True): return self
        def eval(self): return self
    for I in train_incs[:3]:
        assert len(I.lines) == len(I.ids)
        est_tok = sum(len(l) for l in I.lines) / 3
        assert est_tok < 2048, est_tok
    big = max(train_incs, key=lambda I: len(I.ids))
    log('largest incident: %d events, ~%d est tokens' % (len(big.ids), sum(len(l) for l in big.lines) // 3))
    log('sample rendered line: ' + train_incs[0].lines[0])
    enc = StubEnc(64)
    heads = Heads(64).to(DEV)
    pred_a = predict_lm(enc, heads, train_incs[:8], bs=4)
    sym = SymNet().to(DEV)
    pred_c = predict_sym(sym, train_incs[:8])
    bl = blend([pred_a, pred_c], [1.0, 1.0], train_incs[:8])
    for I in train_incs[:3]:
        soft, rsoft, cprob, eprob = bl[I.iid]
        n = len(I.ids)
        assert soft.shape == (n + 1, n) and abs(soft.sum(0) - 1).max() < 1e-3
        edges, root, conc = decode(I, bl[I.iid], t_p2=0.5)
        s = head_score(I, edges, root, conc)
        assert len(conc) <= 40 and all(p in set(I.ids) and c in set(I.ids) for p, c in edges)
        log(f'incident {I.iid}: edges={len(edges)} root={root} conc={len(conc)} head={s[0]:.3f} OK')
    hs = np.array([head_score(I, *decode(I, bl[I.iid]))[0] if I.iid in bl else 0.5 for I in train_incs])
    _ = proxy_final_of(hs)
    log('DRYRUN PASSED')
    raise SystemExit(0)

# ============================== 8. train mode (Colab) ==============================
if MODE == 'train':
    from huggingface_hub import HfApi
    groups = np.array([I.iid for I in train_incs])
    folds = list(GroupKFold(N_FOLDS).split(train_incs, groups=groups))

    # --- member C: v3 symbolic, full OOF (3 seeds) ---
    oof_c = {}
    for fi, (tri, vai) in enumerate(folds):
        tr_set = [train_incs[i] for i in tri]; va_set = [train_incs[i] for i in vai]
        models = [train_sym(tr_set, sd) for sd in SEEDS_V3]
        preds = [predict_sym(m, va_set) for m in models]
        for I in va_set:
            oof_c[I.iid] = tuple(np.mean([p[I.iid][k] for p in preds], 0) for k in range(4))
        del models; gc.collect(); torch.cuda.empty_cache()
        log(f'sym OOF fold {fi} done')

    # --- member A: ModernBERT-large, 2-fold OOF (compute budget) + full-data final ---
    def lm_oof(name, maker, epochs, bs, lr_bb, accum=1, n_oof_folds=2):
        oof = {}
        for fi, (tri, vai) in enumerate(folds[:n_oof_folds]):
            tr_set = [train_incs[i] for i in tri]; va_set = [train_incs[i] for i in vai]
            torch.manual_seed(fi); np.random.seed(fi)
            enc, heads = train_lm_member(name, maker, tr_set, va_set, epochs, bs, lr_bb, 1e-3, accum)
            oof.update(predict_lm(enc, heads, va_set))
            del enc, heads; gc.collect(); torch.cuda.empty_cache()
            log(f'{name} OOF fold {fi} done')
        return oof

    oof_a = lm_oof('mbert', make_mbert, epochs=8, bs=16, lr_bb=3e-5, n_oof_folds=2)
    oof_b = lm_oof('coder', make_coder, epochs=2, bs=4, lr_bb=1e-4, accum=4, n_oof_folds=1)

    # --- blend weight + decode param tuning on the common OOF subset ---
    common = [I for I in train_incs if I.iid in oof_a and I.iid in oof_b]
    log(f'common OOF subset: {len(common)}')
    def tune(preds_list, subset):
        best = (None, -1)
        for wa in [0.2, 0.35, 0.5]:
            for wb in [0.2, 0.35, 0.5]:
                wc = max(0.1, 1 - wa - wb)
                bl = blend(preds_list, [wa, wb, wc], subset)
                params = [0.8, 0.45, 0.5, 0.25, 0.7]
                hs = np.array([head_score(I, *decode(I, bl[I.iid], *params))[0] for I in subset])
                sc = hs.mean()
                if sc > best[1]: best = ((wa, wb, wc), sc)
        return best[0]
    W = tune([oof_a, oof_b, oof_c], common)
    log(f'blend weights (mbert, coder, sym) = {W}')
    bl = blend([oof_a, oof_b, oof_c], W, common)
    # decode grid (coordinate) on blended OOF with proxy-final over the common subset
    def proxy_common(params):
        hs = np.array([head_score(I, *decode(I, bl[I.iid], *params))[0] for I in common])
        return hs.mean()
    params = [0.8, 0.45, 0.5, 0.25, 0.7]
    for pos, opts in [(0, [0.6, 0.8, 1.0]), (4, [None, 0.6, 0.7, 0.85]), (3, [0.0, 0.25, 0.4]),
                      (1, [0.35, 0.45, 0.55]), (2, [0.35, 0.45, 0.55])]:
        scores = []
        for v in opts:
            q = list(params); q[pos] = v
            scores.append((proxy_common(tuple(q)), 0 if v is None else 1, v))
        params[pos] = max(scores)[2]
        log(f'  tuned param{pos} -> {params[pos]} ({max(scores)[0]:.4f})')
    log(f'final decode params: {params}')
    hs = np.array([head_score(I, *decode(I, bl[I.iid], *params))[0] for I in common])
    log('blended OOF (2-fold common subset): head %.4f' % hs.mean())

    # --- dedicated root blend: member weights tuned on OOF root ACCURACY,
    #     threshold fixed in the accuracy-max region (x3 probe showed UNKNOWN-leaning hurts) ---
    def root_acc(wts, subset, ru):
        acc = 0
        for I in subset:
            rs = (wts[0] * oof_a[I.iid][1] + wts[1] * oof_b[I.iid][1] + wts[2] * oof_c[I.iid][1]) / sum(wts)
            n = len(I.ids)
            root = 'UNKNOWN' if rs[n] > ru else I.ids[int(np.argmax(rs[:n]))]
            acc += (str(root) == str(I.root))
        return acc / len(subset)
    Wr = list(W); RU = 0.45
    best_ra = root_acc(Wr, common, RU)
    for it in range(2):
        for wi in range(3):
            for v in [0.1, 0.25, 0.4, 0.55]:
                W2 = list(Wr); W2[wi] = v
                ra = root_acc(W2, common, RU)
                if ra > best_ra: best_ra, Wr = ra, W2
        for v in [0.45, 0.5]:
            ra = root_acc(Wr, common, v)
            if ra > best_ra: best_ra, RU = ra, v
    log(f'root blend Wr={Wr} RU={RU} OOF root acc={best_ra:.4f}')

    # --- final full-data training: mbert x3 seeds, coder x1, sym x3 ---
    MB_SEEDS = [100, 101, 102]
    preds_a = []
    for sd in MB_SEEDS:
        torch.manual_seed(sd); np.random.seed(sd)
        enc_a, heads_a = train_lm_member(f'mbert-final-{sd}', make_mbert, train_incs, [], 8, 16, 3e-5, 1e-3)
        preds_a.append(predict_lm(enc_a, heads_a, test_incs))
        if HF_USER and sd == MB_SEEDS[0]:
            enc_a.backbone.push_to_hub(f'{HF_USER}/opslog-mbert-parser')
            torch.save(heads_a.state_dict(), 'mbert_heads.pt')
            HfApi().upload_file(path_or_fileobj='mbert_heads.pt', path_in_repo='mbert_heads.pt',
                                repo_id=f'{HF_USER}/opslog-mbert-parser')
        del enc_a, heads_a; gc.collect(); torch.cuda.empty_cache()
        log(f'mbert final seed {sd} done')
    pred_a_test = {I.iid: tuple(np.mean([p[I.iid][k] for p in preds_a], 0) for k in range(4)) for I in test_incs}

    torch.manual_seed(101); np.random.seed(101)
    enc_b, heads_b = train_lm_member('coder-final', make_coder, train_incs, [], 2, 4, 1e-4, 1e-3, accum=4)
    pred_b_test = predict_lm(enc_b, heads_b, test_incs)
    if HF_USER:
        enc_b.backbone.push_to_hub(f'{HF_USER}/opslog-coder7b-lora')
        torch.save(heads_b.state_dict(), 'coder_heads.pt')
        HfApi().upload_file(path_or_fileobj='coder_heads.pt', path_in_repo='coder_heads.pt',
                            repo_id=f'{HF_USER}/opslog-coder7b-lora')
    del enc_b, heads_b; gc.collect(); torch.cuda.empty_cache()
    log('coder final done')

    sym_models = [train_sym(train_incs, sd) for sd in SEEDS_V3]
    preds = [predict_sym(m, test_incs) for m in sym_models]
    pred_c_test = {I.iid: tuple(np.mean([p[I.iid][k] for p in preds], 0) for k in range(4)) for I in test_incs}
    log('sym final done')

    # --- round 2: self-training on confident test predictions (our own model only —
    #     hosted-LLM pseudo-labeling is banned; self-training with our trained model is not) ---
    import copy
    bl_test = blend([pred_a_test, pred_b_test, pred_c_test], W, test_incs)
    def inc_conf(I):
        soft = bl_test[I.iid][0]; n = len(I.ids)
        return float(np.mean([soft[:, c].max() for c in range(n)]))
    confs = sorted(inc_conf(I) for I in test_incs)
    thr_conf = confs[len(confs) // 2]           # top half of test by confidence
    pseudo = []
    for I in test_incs:
        if inc_conf(I) < thr_conf: continue
        edges, root, conc = decode(I, bl_test[I.iid], *params)
        P = copy.copy(I)
        idx = {eid: i for i, eid in enumerate(I.ids)}
        n = len(I.ids)
        lab = np.zeros((n, n), np.float32)
        for pp, cc in edges: lab[idx[pp], idx[cc]] = 1
        cl = np.zeros((n, n), np.float32)
        for aa, bb in conc:
            ia, ib = idx[aa], idx[bb]
            if ia > ib: ia, ib = ib, ia
            cl[ia, ib] = 1
        P.lab = lab; P.conc_lab = cl
        P.root_idx = idx[int(root)] if root != 'UNKNOWN' else -1
        P.pseudo = True
        pseudo.append(P)
    log(f'self-training: {len(pseudo)} pseudo-labeled test incidents (conf >= {thr_conf:.3f})')
    aug = train_incs + pseudo

    preds_a2 = []
    for sd in [200, 201]:
        torch.manual_seed(sd); np.random.seed(sd)
        enc_a, heads_a = train_lm_member(f'mbert-r2-{sd}', make_mbert, aug, [], 8, 16, 3e-5, 1e-3)
        preds_a2.append(predict_lm(enc_a, heads_a, test_incs))
        if HF_USER and sd == 200:
            enc_a.backbone.push_to_hub(f'{HF_USER}/opslog-mbert-parser-r2')
            torch.save(heads_a.state_dict(), 'mbert_heads.pt')
            HfApi().upload_file(path_or_fileobj='mbert_heads.pt', path_in_repo='mbert_heads.pt',
                                repo_id=f'{HF_USER}/opslog-mbert-parser-r2')
        del enc_a, heads_a; gc.collect(); torch.cuda.empty_cache()
        log(f'mbert r2 seed {sd} done')
    pred_a2 = {I.iid: tuple(np.mean([p[I.iid][k] for p in preds_a2], 0) for k in range(4)) for I in test_incs}
    sym2 = [train_sym(aug, sd) for sd in [200, 201, 202]]
    preds = [predict_sym(m, test_incs) for m in sym2]
    pred_c2 = {I.iid: tuple(np.mean([p[I.iid][k] for p in preds], 0) for k in range(4)) for I in test_incs}
    log('self-trained members done')

    # --- dumps ---
    import pickle
    with open(f'{DUMP_DIR}/stage2r2_test_probs.pkl', 'wb') as fh:
        pickle.dump({'a': pred_a_test, 'b': pred_b_test, 'c': pred_c_test,
                     'a2': pred_a2, 'c2': pred_c2,
                     'oof_a': oof_a, 'oof_b': oof_b, 'oof_c': oof_c,
                     'W': W, 'Wr': Wr, 'RU': RU, 'params': params}, fh)
    log('prob dumps saved (stage2r2_test_probs.pkl)')

    # --- submission: r1+r2 members blended, dedicated root blend at fixed threshold ---
    bl_full = blend([pred_a_test, pred_b_test, pred_c_test, pred_a2, pred_c2],
                    [W[0], W[1], W[2], W[0], W[2]], test_incs)
    os.makedirs('./working', exist_ok=True)
    rows = []
    for I in test_incs:
        edges, root, conc = decode(I, bl_full[I.iid], *params)
        rs = (Wr[0] * pred_a_test[I.iid][1] + Wr[1] * pred_b_test[I.iid][1] + Wr[2] * pred_c_test[I.iid][1]
              + Wr[0] * pred_a2[I.iid][1] + Wr[2] * pred_c2[I.iid][1])
        rs = rs / (2 * Wr[0] + Wr[1] + 2 * Wr[2])
        n = len(I.ids)
        root = 'UNKNOWN' if rs[n] > RU else I.ids[int(np.argmax(rs[:n]))]
        soft = bl_full[I.iid][0]
        par_p = [float(soft[np.argmax(soft[:n, c]), c]) for c in range(n)]
        conf = float(np.clip(np.mean(par_p) * 0.75 + 0.1, 0, 1))
        rows.append(dict(id=I.iid,
                         causal_edges_json=json.dumps([[int(p), int(c)] for p, c in edges], separators=(',', ':')),
                         root_cause_id=str(root),
                         concurrent_pairs_json=json.dumps([[int(a), int(b)] for a, b in conc], separators=(',', ':')),
                         confidence=round(conf, 4)))
    sub = pd.DataFrame(rows, columns=['id', 'causal_edges_json', 'root_cause_id', 'concurrent_pairs_json', 'confidence'])
    sub = sub.set_index('id').loc[test_df.id.values].reset_index()
    for _, r in sub.iterrows():
        json.loads(r.causal_edges_json); json.loads(r.concurrent_pairs_json)
    sub.to_csv(OUT, index=False)
    log(f'submission written to {OUT}')
# ============================== 9. infer mode (submission env, A10G / 30 min) ==============================
if MODE == 'infer':
    # decode params + blend weights fixed from the Colab tuning run
    W = json.loads(os.environ.get('BLEND_W', '[0.35, 0.35, 0.3]'))
    params = json.loads(os.environ.get('DECODE_PARAMS', '[0.8, 0.45, 0.45, 0.25, 0.7]'))
    params = [None if x == 'null' or x is None else x for x in params]
    INFER_BUDGET_S = float(os.environ.get('INFER_BUDGET_S', 1300))

    preds_list, weights = [], []

    # member C first: trains fully in-env, guarantees a valid submission path
    sym_models = [train_sym(train_incs, sd) for sd in SEEDS_V3]
    preds = [predict_sym(m, test_incs) for m in sym_models]
    pred_c = {I.iid: tuple(np.mean([p[I.iid][k] for p in preds], 0) for k in range(4)) for I in test_incs}
    preds_list.append(pred_c); weights.append(W[2])
    del sym_models; gc.collect(); torch.cuda.empty_cache()
    log('sym member ready')

    def try_member(name, loader, heads_file, repo, w):
        if time.time() - T_START > INFER_BUDGET_S:
            log(f'skip {name}: time budget'); return
        try:
            from huggingface_hub import hf_hub_download
            enc, d = loader()
            heads = Heads(d).to(DEV)
            hp = hf_hub_download(repo_id=repo, filename=heads_file)
            heads.load_state_dict(torch.load(hp, map_location=DEV))
            preds_list.append(predict_lm(enc, heads, test_incs))
            weights.append(w)
            del enc, heads; gc.collect(); torch.cuda.empty_cache()
            log(f'{name} member ready')
        except Exception as ex:
            log(f'{name} failed: {type(ex).__name__}: {str(ex)[:150]}')

    if MBERT_TUNED:
        try_member('mbert', make_mbert, 'mbert_heads.pt', MBERT_TUNED, W[0])
    if CODER_TUNED:
        try_member('coder', make_coder, 'coder_heads.pt', CODER_TUNED, W[1])

    bl_test = blend(preds_list, weights, test_incs)
    os.makedirs('./working', exist_ok=True)
    rows = []
    for I in test_incs:
        edges, root, conc = decode(I, bl_test[I.iid], *params)
        soft, rsoft, cprob, eprob = bl_test[I.iid]
        n = len(I.ids)
        par_p = [float(soft[np.argmax(soft[:n, c]), c]) for c in range(n)]
        conf = float(np.clip(np.mean(par_p) * 0.75 + 0.1, 0, 1))
        rows.append(dict(id=I.iid,
                         causal_edges_json=json.dumps([[int(p), int(c)] for p, c in edges], separators=(',', ':')),
                         root_cause_id=str(root),
                         concurrent_pairs_json=json.dumps([[int(a), int(b)] for a, b in conc], separators=(',', ':')),
                         confidence=round(conf, 4)))
    sub = pd.DataFrame(rows, columns=['id', 'causal_edges_json', 'root_cause_id', 'concurrent_pairs_json', 'confidence'])
    sub = sub.set_index('id').loc[test_df.id.values].reset_index()
    assert len(sub) == len(test_df) and sub.id.is_unique
    assert sub.confidence.between(0, 1).all()
    for _, r in sub.iterrows():
        json.loads(r.causal_edges_json); json.loads(r.concurrent_pairs_json)
    sub.to_csv(OUT, index=False)
    log(f'submission written to {OUT} ({len(sub)} rows, {len(preds_list)} members)')
