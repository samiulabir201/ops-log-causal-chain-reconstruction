# =====================================================================================
# Ops-Log Causal-Chain Reconstruction — Stage 1 solution (shared source for notebooks)
#
# Architecture (no fine-tuning; all trainable parts are light and train in-env):
#   frozen HF encoder (Harrier-OSS-v1-27B int4 -> Qwen3-Embedding-8B bf16 fallback)
#   embeds each raw log line; concatenated with hashed char-ngram vectors and
#   engineered per-event features -> shallow transformer context encoder over the
#   incident's events -> biaffine parent scorer with NULL parent (dependency-parsing
#   view of the causal cascade) + root/UNKNOWN head. Decoded as a cycle-free
#   near-tree; concurrent pairs = mutually-unreachable events within 100ms;
#   confidence from a LightGBM regressor trained on in-env OOF predictions.
# =====================================================================================
import os, re, json, math, time, gc, collections, itertools, pickle, warnings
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

# ---- encoder preference chain (first that loads wins) ----
ENCODERS = [
    dict(name='microsoft/harrier-oss-v1-27b', quant='int4'),
    dict(name='Qwen/Qwen3-Embedding-8B', quant='bf16'),
]
EMB_BUDGET_S = float(os.environ.get('EMB_BUDGET_S', 1200))  # skip big encoder if past this
HASH_DIM = 192
SEEDS = [0, 1, 2, 3, 4]
EPOCHS = 14
N_FOLDS = 4
DT_LO, DT_HI = -300, 500
SEV = {'INFO': 0, 'WARN': 1, 'ERR': 2, 'CRIT': 3}

def log(msg):
    print('[%6.0fs] %s' % (time.time() - T_START, msg), flush=True)

# ============================== 1. data ==============================
train_df = pd.read_csv(f'{DATA}/train.csv')
test_df = pd.read_csv(f'{DATA}/test.csv')
log(f'train {train_df.shape} test {test_df.shape}')

# ============================== 2. frozen embeddings ==============================
def collect_lines(df):
    lines, keys = [], []
    for _, row in df.iterrows():
        for e in json.loads(row.events_json):
            lines.append(e['raw_line']); keys.append((row.id, e['event_id']))
    return lines, keys

tr_lines, tr_keys = collect_lines(train_df)
te_lines, te_keys = collect_lines(test_df)
all_lines = tr_lines + te_lines
all_keys = [('tr',) + k for k in tr_keys] + [('te',) + k for k in te_keys]

def embed_with_transformers(model_name, quant, lines, batch_size=64, max_len=64):
    from transformers import AutoTokenizer, AutoModel
    kw = dict(trust_remote_code=True)
    if quant == 'int4':
        from transformers import BitsAndBytesConfig
        kw['quantization_config'] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_quant_type='nf4', bnb_4bit_use_double_quant=True)
        kw['device_map'] = 'auto'
    else:
        kw['torch_dtype'] = torch.bfloat16
        kw['device_map'] = 'auto'
    tok = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModel.from_pretrained(model_name, **kw)
    model.eval()
    outs = []
    with torch.no_grad():
        for i in range(0, len(lines), batch_size):
            b = lines[i:i + batch_size]
            enc = tok(b, padding=True, truncation=True, max_length=max_len, return_tensors='pt')
            enc = {k: v.to(model.device) for k, v in enc.items()}
            h = model(**enc).last_hidden_state            # B,L,D
            am = enc['attention_mask'].unsqueeze(-1)
            # last-token pooling (decoder-style embedders) with mean-pool fallback blend
            idx = enc['attention_mask'].sum(1) - 1
            last = h[torch.arange(h.shape[0], device=h.device), idx]
            mean = (h * am).sum(1) / am.sum(1)
            v = torch.nn.functional.normalize((last + mean) / 2, dim=-1)
            outs.append(v.float().cpu().numpy())
            if i % (batch_size * 50) == 0:
                log(f'  embedded {i}/{len(lines)}')
    del model
    gc.collect(); torch.cuda.empty_cache()
    return np.concatenate(outs, 0)

REAL_EMB = None
if os.environ.get('EMB_CACHE') and os.path.exists(os.environ['EMB_CACHE']):
    REAL_EMB = np.load(os.environ['EMB_CACHE'])
    log(f'loaded cached embeddings {REAL_EMB.shape}')
else:
    for spec in ENCODERS:
        if time.time() - T_START > EMB_BUDGET_S:
            log(f"time budget exceeded, skipping {spec['name']}")
            continue
        try:
            log(f"loading encoder {spec['name']} ({spec['quant']})")
            REAL_EMB = embed_with_transformers(spec['name'], spec['quant'], all_lines)
            log(f"encoder {spec['name']} ok, emb {REAL_EMB.shape}")
            break
        except Exception as ex:
            log(f"encoder {spec['name']} failed: {type(ex).__name__}: {str(ex)[:200]}")
            gc.collect(); torch.cuda.empty_cache()
if REAL_EMB is None:
    log('WARNING: no frozen encoder available — proceeding with hashed n-grams only')
    REAL_EMB = np.zeros((len(all_lines), 8), np.float32)
# PCA-free dim cap: project very wide embeddings to 512 dims with a fixed random matrix
if REAL_EMB.shape[1] > 512:
    rng = np.random.RandomState(0)
    P = rng.normal(0, 1 / math.sqrt(REAL_EMB.shape[1]), (REAL_EMB.shape[1], 512)).astype(np.float32)
    REAL_EMB = REAL_EMB @ P
    REAL_EMB /= np.linalg.norm(REAL_EMB, axis=1, keepdims=True) + 1e-8
R_DIM = REAL_EMB.shape[1]
EMB_IDX = {k: i for i, k in enumerate(all_keys)}
EMB_DIM = HASH_DIM + R_DIM
log(f'total per-line embedding dim {EMB_DIM}')

# ============================== 3. features ==============================
def fields(raw):
    return {m.group(1): m.group(2) for m in re.finditer(r'(\w+)=([\w\-]+)', raw)}

def hash_embed(line, dim=HASH_DIM):
    v = np.zeros(dim, np.float32)
    for t in re.findall(r'\w+', line):
        for n in (3, 4):
            for i in range(len(t) - n + 1):
                v[hash(t[i:i+n]) % dim] += 1.0
    nrm = np.linalg.norm(v)
    return v / nrm if nrm > 0 else v

def num_or_none(v):
    try: return int(v)
    except Exception: return None

N_EVF = 16
def event_feats(e, f, inc):
    x = np.zeros(N_EVF, np.float32)
    x[SEV.get(e['severity'], 1)] = 1
    x[4] = 1 if 'op' in f else 0
    x[5] = 1 if 'link' in f else 0
    x[6] = 1 if 'u' in f else 0
    x[7] = e['ts_ms'] / max(inc['max_ts'], 1)
    x[8] = e['ts_ms'] / 1000.0
    x[9] = math.log1p(inc['n']) / 4
    x[10] = inc['svc_cnt'][e['service_code']] / inc['n']
    x[11] = inc['tpl_cnt'][e['template_id']] / inc['n']
    x[12] = inc['ts_cnt'][e['ts_ms']] / inc['n']
    x[13] = 1 if e['service_code'] in inc['hint'] else 0
    x[14] = 1 if e['ts_ms'] == 0 else 0
    x[15] = 1 if e['ts_ms'] == inc['max_ts'] else 0
    return x

N_PF = 26
def pair_feats(ea, eb, fa, fb):
    x = np.zeros(N_PF, np.float32)
    dt = eb['ts_ms'] - ea['ts_ms']
    for bi, b in enumerate([-300, -200, -100, 0, 100, 200, 300, 400, 500]):
        if dt == b: x[bi] = 1
    x[9] = dt / 500.0
    x[10] = int(ea['service_code'] == eb['service_code'])
    x[11] = int(ea['template_id'] == eb['template_id'])
    shared = 0; shared_id = 0; nd1 = 0
    for k in set(fa) & set(fb):
        if k == 'svc': continue
        va, vb = fa[k], fb[k]
        if va == vb and va != '-':
            shared += 1
            if k in ('link', 'u', 'ref', 'code', 'rc', 'm', 'x', 'span'): shared_id += 1
        na_, nb_ = num_or_none(va), num_or_none(vb)
        if na_ is not None and nb_ is not None and len(va) <= 2 and nb_ - na_ == 1: nd1 = 1
    x[12] = shared / 4.0
    x[13] = shared_id / 2.0
    x[14] = int(fa.get('link') is not None and fa.get('link') == fb.get('link'))
    x[15] = int(fa.get('u') is not None and fa.get('u') == fb.get('u'))
    x[16] = int(fa.get('code') is not None and fa.get('code') == fb.get('code'))
    x[17] = int(fa.get('rc') is not None and fa.get('rc') == fb.get('rc'))
    x[18] = int(fa.get('state') is not None and fa.get('state') == fb.get('state'))
    x[19] = int(fa.get('op') is not None and fa.get('op') == fb.get('op'))
    x[20] = nd1
    pl = 0
    for c1, c2 in zip(fa.get('span', ''), fb.get('span', '')):
        if c1 == c2: pl += 1
        else: break
    x[21] = pl / 6.0
    x[22] = SEV.get(ea['severity'], 1) / 3.0
    x[23] = SEV.get(eb['severity'], 1) / 3.0
    x[24] = (SEV.get(ea['severity'], 1) - SEV.get(eb['severity'], 1)) / 3.0
    x[25] = int(dt < 0)
    return x

class Incident:
    pass

def build_incident(row, split, labeled):
    ev = json.loads(row.events_json)
    ev.sort(key=lambda e: (e['ts_ms'], e['event_id']))
    n = len(ev)
    F = [fields(e['raw_line']) for e in ev]
    inc = {'n': n, 'max_ts': max(e['ts_ms'] for e in ev),
           'svc_cnt': collections.Counter(e['service_code'] for e in ev),
           'tpl_cnt': collections.Counter(e['template_id'] for e in ev),
           'ts_cnt': collections.Counter(e['ts_ms'] for e in ev),
           'hint': set(re.findall(r'svc_\w+', str(row.fleet_hint)))}
    I = Incident()
    I.iid = row.id; I.ids = [e['event_id'] for e in ev]; I.ev = ev
    I.ts = {e['event_id']: e['ts_ms'] for e in ev}
    I.emb = np.stack([np.concatenate([hash_embed(e['raw_line']),
                                      REAL_EMB[EMB_IDX[(split, row.id, e['event_id'])]]])
                      for e in ev]).astype(np.float32)
    I.evf = np.stack([event_feats(e, F[i], inc) for i, e in enumerate(ev)])
    pf = np.zeros((n, n, N_PF), np.float32); mask = np.zeros((n, n), np.float32)
    for a in range(n):
        for b in range(n):
            if a == b: continue
            dt = ev[b]['ts_ms'] - ev[a]['ts_ms']
            if DT_LO <= dt <= DT_HI:
                mask[a, b] = 1
                pf[a, b] = pair_feats(ev[a], ev[b], F[a], F[b])
    I.pf = pf; I.mask = mask
    I.lab = None
    if labeled:
        edges = json.loads(row.causal_edges_json)
        idx = {eid: i for i, eid in enumerate(I.ids)}
        lab = np.zeros((n, n), np.float32)
        for p, c in edges: lab[idx[p], idx[c]] = 1
        I.lab = lab; I.true_edges = edges
        I.root = row.root_cause_id; I.conc = json.loads(row.concurrent_pairs_json)
        I.root_idx = idx[int(row.root_cause_id)] if row.root_cause_id != 'UNKNOWN' else -1
    return I

log('building incidents...')
train_incs = [build_incident(r, 'tr', True) for _, r in train_df.iterrows()]
test_incs = [build_incident(r, 'te', False) for _, r in test_df.iterrows()]
log('incidents built')

# ============================== 4. model ==============================
D = 192
class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = nn.Sequential(nn.Linear(EMB_DIM + N_EVF, D), nn.GELU(), nn.LayerNorm(D))
        enc = nn.TransformerEncoderLayer(D, 8, D * 4, dropout=0.15, batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(enc, 3)
        self.head_p = nn.Linear(D, D); self.head_c = nn.Linear(D, D)
        self.bil = nn.Parameter(torch.zeros(D, D))
        self.pmlp = nn.Sequential(nn.Linear(N_PF + 2 * D, 128), nn.GELU(), nn.Dropout(0.1), nn.Linear(128, 1))
        self.null_logit = nn.Sequential(nn.Linear(D, 64), nn.GELU(), nn.Linear(64, 1))
        self.root_head = nn.Sequential(nn.Linear(D, 64), nn.GELU(), nn.Linear(64, 1))
    def forward(self, emb, evf, pf, pad):
        h = self.proj(torch.cat([emb, evf], -1))
        h = self.enc(h, src_key_padding_mask=~pad.bool())
        hp = self.head_p(h); hc = self.head_c(h)
        bi = torch.einsum('bpd,de,bce->bpc', hp, self.bil, hc) / math.sqrt(D)
        B, N, _ = h.shape
        pe = torch.cat([pf, hp.unsqueeze(2).expand(B, N, N, D), hc.unsqueeze(1).expand(B, N, N, D)], -1)
        logit = bi + self.pmlp(pe).squeeze(-1)
        nullog = self.null_logit(h).squeeze(-1)
        rootlog = self.root_head(h).squeeze(-1)
        return logit, nullog, rootlog

def make_batch(batch):
    B = len(batch); N = max(len(I.ids) for I in batch)
    emb = np.zeros((B, N, EMB_DIM), np.float32); evf = np.zeros((B, N, N_EVF), np.float32)
    pf = np.zeros((B, N, N, N_PF), np.float32); mask = np.zeros((B, N, N), np.float32)
    lab = np.zeros((B, N, N), np.float32); pad = np.zeros((B, N), np.float32)
    rt = np.full((B,), -100, np.int64)
    for i, I in enumerate(batch):
        n = len(I.ids)
        emb[i, :n] = I.emb; evf[i, :n] = I.evf; pf[i, :n, :n] = I.pf
        mask[i, :n, :n] = I.mask; pad[i, :n] = 1
        if I.lab is not None:
            lab[i, :n, :n] = I.lab
            rt[i] = I.root_idx if I.root_idx >= 0 else -1
    to = lambda x: torch.from_numpy(x).to(DEV)
    return to(emb), to(evf), to(pf), to(mask), to(lab), to(pad), to(rt)

def train_model(tr_set, seed, epochs=EPOCHS):
    torch.manual_seed(seed); np.random.seed(seed)
    model = Net().to(DEV)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    steps = epochs * ((len(tr_set) + 31) // 32)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 1e-3, steps, pct_start=0.15)
    for ep in range(epochs):
        model.train()
        perm = np.random.permutation(len(tr_set))
        for i in range(0, len(perm), 32):
            b = [tr_set[j] for j in perm[i:i + 32]]
            emb, evf, pf, mask, lab, pad, rt = make_batch(b)
            logit, nullog, rootlog = model(emb, evf, pf, pad)
            w = mask * (1 + 9 * lab)
            l_bce = (Fn.binary_cross_entropy_with_logits(logit, lab, reduction='none') * w).sum() / w.sum()
            neg = torch.finfo(logit.dtype).min
            cl = logit.masked_fill(mask == 0, neg)
            cl = torch.cat([cl, nullog.unsqueeze(1)], 1)
            tgt = lab.argmax(1)
            has_par = lab.sum(1) > 0
            tgt = torch.where(has_par, tgt, torch.full_like(tgt, cl.shape[1] - 1))
            ce = Fn.cross_entropy(cl.transpose(1, 2).reshape(-1, cl.shape[1]), tgt.reshape(-1), reduction='none')
            ce = (ce.reshape(tgt.shape) * pad).sum() / pad.sum()
            B_, N_ = rootlog.shape
            rl = torch.cat([rootlog.masked_fill(pad == 0, neg), torch.zeros(B_, 1, device=DEV)], 1)
            rt2 = torch.where(rt < 0, torch.full_like(rt, N_), rt)
            l_root = Fn.cross_entropy(rl, rt2, reduction='mean')
            loss = l_bce + 0.5 * ce + 0.3 * l_root
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step()
    return model

def predict(model, subset, bs=32):
    model.eval(); out = {}
    with torch.no_grad():
        for i in range(0, len(subset), bs):
            b = subset[i:i + bs]
            emb, evf, pf, mask, lab, pad, rt = make_batch(b)
            logit, nullog, rootlog = model(emb, evf, pf, pad)
            neg = torch.finfo(logit.dtype).min
            cl = logit.masked_fill(mask == 0, neg)
            cl = torch.cat([cl, nullog.unsqueeze(1)], 1)
            soft = torch.softmax(cl, 1)
            rl = torch.cat([rootlog.masked_fill(pad == 0, neg), torch.zeros(len(b), 1, device=DEV)], 1)
            rsoft = torch.softmax(rl, 1)
            Nb = pad.shape[1]
            for j, I in enumerate(b):
                n = len(I.ids)
                out[I.iid] = (soft[j].cpu().numpy()[list(range(n)) + [Nb], :n],
                              rsoft[j].cpu().numpy()[list(range(n)) + [Nb]])
    return out

def ens_predict(models, subset):
    preds = [predict(m, subset) for m in models]
    out = {}
    for I in subset:
        out[I.iid] = (np.mean([p[I.iid][0] for p in preds], 0),
                      np.mean([p[I.iid][1] for p in preds], 0))
    return out

# ============================== 5. decode + scoring ==============================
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
    p = tp / len(pred); r = tp / len(true)
    return 2 * p * r / (p + r)

def decode(I, pred, thr_null=0.8, root_unk_thr=0.4, conc_dt=100):
    soft, rsoft = pred
    n = len(I.ids)
    cands = []
    for c in range(n):
        p = int(np.argmax(soft[:n, c]))
        if soft[p, c] > soft[n, c] * thr_null:
            cands.append((soft[p, c], p, c))
    # cycle-guarded greedy insert (highest prob first)
    cands.sort(reverse=True)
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
        if reaches(c, p):
            continue
        adj[p].add(c)
        edges.append([I.ids[p], I.ids[c]])
    # root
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
    conc_cand = sorted((abs(I.ts[a] - I.ts[b]), a, b)
                       for a, b in itertools.combinations(sorted(I.ids), 2)
                       if (a, b) not in reach and (b, a) not in reach
                       and abs(I.ts[a] - I.ts[b]) <= conc_dt)
    # train labels are capped at 40 pairs; over-long JSON cells score zero
    conc = [[a, b] for _, a, b in conc_cand[:40]]
    edges = edges[:50]
    return edges, root, conc

def head_score(I, edges, root, conc):
    ef = f1({tuple(e) for e in edges}, {tuple(e) for e in I.true_edges})
    rs = 1.0 if str(root) == str(I.root) else 0.0
    cf = f1({frozenset(p) for p in conc}, {frozenset(p) for p in I.conc})
    os_ = f1(transitive_pairs(edges, I.ids), transitive_pairs(I.true_edges, I.ids))
    return 0.52 * ef + 0.22 * rs + 0.16 * cf + 0.08 * os_, ef, rs, cf, os_

# ============================== 6. in-env OOF for calibration ==============================
log('OOF training for calibration...')
groups = np.array([I.iid for I in train_incs])
oof = {}
for fi, (tri, vai) in enumerate(GroupKFold(N_FOLDS).split(train_incs, groups=groups)):
    tr_set = [train_incs[i] for i in tri]; va_set = [train_incs[i] for i in vai]
    models = [train_model(tr_set, sd) for sd in SEEDS[:3]]  # 3 seeds for OOF speed
    oof.update(ens_predict(models, va_set))
    del models; gc.collect(); torch.cuda.empty_cache()
    log(f'OOF fold {fi} done')

# tune decode thresholds on OOF
best = (None, -1)
for tn in [0.6, 0.8, 1.0]:
    for ru in [0.35, 0.4, 0.5]:
        hs = [head_score(I, *decode(I, oof[I.iid], thr_null=tn, root_unk_thr=ru))[0] for I in train_incs]
        m_ = float(np.mean(hs))
        if m_ > best[1]: best = ((tn, ru), m_)
THR_NULL, ROOT_UNK = best[0]
log(f'tuned thr_null={THR_NULL} root_unk={ROOT_UNK} OOF head={best[1]:.4f}')

# confidence regressor on OOF
def conf_feats(I, pred, edges, root, conc):
    soft, rsoft = pred
    n = len(I.ids)
    par_p = [float(soft[np.argmax(soft[:n, c]), c]) for c in range(n)]
    return [n, len(edges), len(conc), float(np.mean(par_p)), float(np.median(par_p)),
            float(rsoft[n]), float(np.max(rsoft[:n])) if n else 0.0,
            len(edges) / n, float(np.min(par_p))]

Xr, yr = [], []
oof_rows = []
for I in train_incs:
    edges, root, conc = decode(I, oof[I.iid], THR_NULL, ROOT_UNK)
    h, ef, rs, cf, os_ = head_score(I, edges, root, conc)
    Xr.append(conf_feats(I, oof[I.iid], edges, root, conc)); yr.append(h)
    oof_rows.append((h, ef, rs, cf, os_))
Xr = np.array(Xr, np.float32); yr = np.array(yr)
conf_model = lgb.train(dict(objective='l2', learning_rate=0.05, num_leaves=15,
                            min_data_in_leaf=40, verbose=-1, seed=0),
                       lgb.Dataset(Xr, yr), num_boost_round=250)
oof_arr = np.array(oof_rows)
log('OOF: head %.4f edge %.4f root %.4f conc %.4f ord %.4f' % tuple(oof_arr.mean(0)))
# per-row expected score incl calibration (diagnostic)
conf_oof = np.clip(conf_model.predict(Xr) / 0.98, 0, 1)
row_scores = oof_arr[:, 0] + 0.02 * (1 - np.abs(conf_oof - oof_arr[:, 0] / 0.98))
log('OOF mean row_score %.4f' % row_scores.mean())

# ============================== 7. final model on all train ==============================
log('training final ensemble on all train data...')
final_models = [train_model(train_incs, sd) for sd in SEEDS]
test_pred = ens_predict(final_models, test_incs)
log('test predicted')

# ============================== 8. submission ==============================
os.makedirs('./working', exist_ok=True)
rows = []
for I in test_incs:
    edges, root, conc = decode(I, test_pred[I.iid], THR_NULL, ROOT_UNK)
    conf = float(np.clip(conf_model.predict(
        np.array([conf_feats(I, test_pred[I.iid], edges, root, conc)], np.float32))[0] / 0.98, 0, 1))
    idset = set(I.ids)
    edges = [[int(p), int(c)] for p, c in edges if p in idset and c in idset]
    conc = [[int(a), int(b)] for a, b in conc if a in idset and b in idset]
    rows.append(dict(id=I.iid,
                     causal_edges_json=json.dumps(edges, separators=(',', ':')),
                     root_cause_id=str(root),
                     concurrent_pairs_json=json.dumps(conc, separators=(',', ':')),
                     confidence=round(conf, 4)))
sub = pd.DataFrame(rows, columns=['id', 'causal_edges_json', 'root_cause_id',
                                  'concurrent_pairs_json', 'confidence'])
# exact id set / order of test.csv
sub = sub.set_index('id').loc[test_df.id.values].reset_index()
assert list(sub.columns) == ['id', 'causal_edges_json', 'root_cause_id', 'concurrent_pairs_json', 'confidence']
assert len(sub) == len(test_df) and sub.id.is_unique
assert sub.confidence.between(0, 1).all() and np.isfinite(sub.confidence).all()
for _, r in sub.iterrows():
    json.loads(r.causal_edges_json); json.loads(r.concurrent_pairs_json)
sub.to_csv(OUT, index=False)
log(f'submission written to {OUT} ({len(sub)} rows)')
