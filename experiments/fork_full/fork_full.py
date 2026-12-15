# Full fork experiment on Qwen3 0.6B and GSM8K.
#
# Part 1, kill test with ground truth. For held out uncertain questions, force the top token and the
# 2nd token S times each at every candidate position and measure theta, the change in share of right
# answers. Tests A1 forks are rare, A2 entropy does not already find them, A3 a hidden state probe
# beats logit features on unseen questions, A4 labels are reliable.
#
# Part 2, the free data detector. On other questions, sample answers normally. At every position
# where the sampler picked the top or the 2nd token, record X (hidden state), D (picked the 2nd),
# e (the sampler's exact chance of the 2nd, from the softmax) and Y (final answer right). Learn
# theta(X) with DML (an R learner with the known e) and with a plain T learner, and score both
# against the Part 1 ground truth on questions they never saw.
#
# A time budget keeps the whole run inside Kaggle's session limit.

import os, re, json, time, random, subprocess, sys

def _needs_install():
    try:
        import transformers, datasets  # noqa: F401
        major, minor = (int(x) for x in transformers.__version__.split(".")[:2])
        return (major, minor) < (4, 51)
    except Exception:
        return True
if not os.environ.get("FORK_SMOKE") and _needs_install():
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "transformers>=4.51", "datasets"], check=False)

import numpy as np, pandas as pd, torch

CFG = dict(
    MODEL="Qwen/Qwen3-0.6B",
    SCREEN_MAX=320, SCREEN_CHUNK=40, SAMPLES=16,   # every screened question gets 16 normal answers
    ACC_LO=0.2, ACC_HI=0.8,
    N_GT_Q=40,               # uncertain questions held out for ground truth
    MIN_ALT_P=0.05, MAX_POS_PER_Q=30, S=16,
    MAX_NEW=320, TEMP=0.7, BATCH=64,
    LAYERS=(14, -1), PCA_DIM=32, SEED=0,
    FORK_THETA=0.5, FORK_TVD=0.5,
    BUDGET_H=10.0,           # stop new work after this many hours, Kaggle allows 12
    RESERVE_H=1.0,           # time kept for analysis at the end
    SCREEN_BUDGET_H=2.0,
)
KILL = dict(A4_min_reliability=0.5, A1_min_fork_share=0.02, A1_max_fork_share=0.30,
            A2_max_entropy_auc=0.80, A3_min_hidden_auc=0.60, A3_min_auc_gain=0.05,
            B_min_auc_gain_over_entropy=0.05)
OUT = "/kaggle/working" if os.path.isdir("/kaggle/working") else "."
SMOKE = bool(os.environ.get("FORK_SMOKE"))
if SMOKE:
    CFG.update(SCREEN_MAX=40, SCREEN_CHUNK=20, SAMPLES=4, N_GT_Q=6, MAX_POS_PER_Q=6, S=4, MAX_NEW=24,
               BATCH=16, LAYERS=(8, -1), BUDGET_H=0.5, RESERVE_H=0.0, SCREEN_BUDGET_H=0.2,
               FORK_THETA=float(os.environ.get("SMOKE_THETA", 0.5)), MIN_ALT_P=0.0)
random.seed(CFG["SEED"]); np.random.seed(CFG["SEED"]); torch.manual_seed(CFG["SEED"])
T0 = time.time()
def hours(): return (time.time() - T0) / 3600
def log(msg): print(f"[{hours()*60:7.1f} min] {msg}", flush=True)

# ---------------------------------------------------------------- model and helpers
def load_model(name):
    from transformers import AutoTokenizer, AutoModelForCausalLM
    tok = AutoTokenizer.from_pretrained(name); tok.padding_side = "left"
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if dev == "cuda" else torch.float32
    model = AutoModelForCausalLM.from_pretrained(name, torch_dtype=dtype).to(dev).eval()
    return tok, model, dev

def load_questions():
    from datasets import load_dataset
    ds = load_dataset("openai/gsm8k", "main", split="test").shuffle(seed=CFG["SEED"])
    return [(r["question"], r["answer"].split("####")[-1]) for r in ds]

if SMOKE:
    from smoke_helpers import load_model, load_questions  # noqa: F811

tok, model, DEV = load_model(CFG["MODEL"])
PAD = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
EOS = model.generation_config.eos_token_id
EOS = set(EOS if isinstance(EOS, (list, tuple)) else [EOS]) | {tok.eos_token_id}
log(f"cuda={torch.cuda.is_available()} " + (torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"))

def prompt_ids(q):
    msgs = [{"role": "user", "content": q.strip() + "\n\nSolve this step by step in a few short lines. "
             "End with a final line of the form 'Answer: <number>'."}]
    text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    return tok(text, add_special_tokens=False).input_ids

with torch.no_grad():
    _l = model(torch.tensor([prompt_ids("What is 2 + 3?")], device=DEV)).logits
if not torch.isfinite(_l).all():
    log("fp16 gave non finite logits, switching to float32"); model = model.float()

NUM = re.compile(r"-?\d[\d,]*(?:\.\d+)?")
def norm(s):
    if s is None: return None
    s = s.replace(",", "").replace("$", "").strip().rstrip(".")
    try: v = float(s)
    except ValueError: return None
    return str(int(round(v))) if abs(v - round(v)) < 1e-9 else f"{v:.4f}"

def extract(text):
    m = re.search(r"Answer\s*[:：]\s*\$?\s*(-?[\d,]*\.?\d+)", text)
    if m: return norm(m.group(1))
    nums = NUM.findall(text)
    return norm(nums[-1]) if nums else None

@torch.no_grad()
def generate(prefixes, sample=True):
    outs = [None] * len(prefixes)
    order = sorted(range(len(prefixes)), key=lambda i: len(prefixes[i]))
    for b in range(0, len(order), CFG["BATCH"]):
        idx = order[b:b + CFG["BATCH"]]
        L = max(len(prefixes[i]) for i in idx)
        ids = torch.full((len(idx), L), PAD, dtype=torch.long)
        mask = torch.zeros((len(idx), L), dtype=torch.long)
        for r, i in enumerate(idx):
            p = prefixes[i]; ids[r, L - len(p):] = torch.tensor(p); mask[r, L - len(p):] = 1
        kw = dict(do_sample=True, temperature=CFG["TEMP"], top_p=1.0, top_k=0) if sample else \
             dict(do_sample=False, temperature=None, top_p=None, top_k=None)
        g = model.generate(input_ids=ids.to(DEV), attention_mask=mask.to(DEV), max_new_tokens=CFG["MAX_NEW"],
                           pad_token_id=PAD, eos_token_id=list(EOS), **kw)
        for r, i in enumerate(idx):
            new = g[r, L:].tolist()
            cut = next((k for k, x in enumerate(new) if x in EOS), len(new))
            outs[i] = new[:cut]
    return outs

@torch.no_grad()
def read_path(pids, toks):
    """Hidden states and next token chances for every position of an answer path."""
    P, L = len(pids), len(toks)
    out = model(torch.tensor([pids + toks], device=DEV), output_hidden_states=True)
    logits = out.logits[0, P - 1:P - 1 + L].float()
    hs = np.concatenate([out.hidden_states[l][0, P - 1:P - 1 + L].float().cpu().numpy()
                         for l in CFG["LAYERS"]], axis=1).astype(np.float16)
    return logits, hs

# ---------------------------------------------------------------- stage 1, screening with normal answers
questions = load_questions()
screened = []          # dict(q, gold, pids, samples=[token lists], acc)
pos = 0
while pos < min(CFG["SCREEN_MAX"], len(questions)) and hours() < CFG["SCREEN_BUDGET_H"]:
    chunk = questions[pos:pos + CFG["SCREEN_CHUNK"]]; pos += len(chunk)
    pids = [prompt_ids(q) for q, _ in chunk]
    t = time.time()
    outs = generate([p for p in pids for _ in range(CFG["SAMPLES"])], sample=True)
    log(f"screened {pos} questions, {sum(len(o) for o in outs)/(time.time()-t):.0f} new tokens per second")
    for qi, ((q, gold), p) in enumerate(zip(chunk, pids)):
        samp = outs[qi * CFG["SAMPLES"]:(qi + 1) * CFG["SAMPLES"]]
        right = [extract(tok.decode(o, skip_special_tokens=True)) == norm(gold) for o in samp]
        screened.append(dict(q=q, gold=norm(gold), pids=p, samples=samp, right=right, acc=float(np.mean(right))))
accs = np.array([s["acc"] for s in screened])
log(f"screened {len(screened)} questions, mean accuracy {accs.mean():.2f}")

uncertain = [i for i, s in enumerate(screened) if SMOKE or CFG["ACC_LO"] <= s["acc"] <= CFG["ACC_HI"]]
gt_ids = uncertain[:CFG["N_GT_Q"]]
nat_ids = [i for i in range(len(screened)) if i not in set(gt_ids)]
log(f"{len(gt_ids)} ground truth questions, {len(nat_ids)} questions for normal answer data")

# ---------------------------------------------------------------- stage 2, free data rows from normal answers
TEMP = CFG["TEMP"]
nat_rows, nat_X = [], []
for qi in nat_ids:
    s = screened[qi]
    for ai, (samp, right) in enumerate(zip(s["samples"], s["right"])):
        if len(samp) < 2: continue
        logits, hs = read_path(s["pids"], samp)
        probs = (logits / TEMP).softmax(-1)          # the sampler's real chances
        top2 = probs.topk(2, dim=-1)
        for t in range(len(samp)):
            p1, p2 = float(top2.values[t, 0]), float(top2.values[t, 1])
            if p2 < CFG["MIN_ALT_P"]: continue
            tk = samp[t]
            if tk not in (int(top2.indices[t, 0]), int(top2.indices[t, 1])): continue
            nat_rows.append(dict(qi=qi, ai=ai, t=t, D=int(tk == int(top2.indices[t, 1])), e=p2 / (p1 + p2),
                                 Y=int(right), p1=p1, p2=p2,
                                 entropy=float(-(probs[t] * torch.log(probs[t].clamp_min(1e-12))).sum())))
            nat_X.append(hs[t])
nat = pd.DataFrame(nat_rows); NX = np.asarray(nat_X, dtype=np.float32)
nat.to_csv(f"{OUT}/natural_rows.csv", index=False)
log(f"{len(nat)} free data rows from {nat.ai.groupby(nat.qi).nunique().sum() if len(nat) else 0} answers, "
    f"2nd choice picked in {nat.D.mean() if len(nat) else 0:.1%}")

# ---------------------------------------------------------------- stage 3, ground truth by forced reruns
gt = [screened[i] for i in gt_ids]
greedy = generate([g["pids"] for g in gt], sample=False)
rng = np.random.default_rng(CFG["SEED"])
cand_rows, H = [], []
for gi, (g, base) in enumerate(zip(gt, greedy)):
    if len(base) < 2: continue
    g["base"] = base
    logits, hs = read_path(g["pids"], base)
    probs = logits.softmax(-1)
    cand = []
    for t in range(len(base)):
        pr = probs[t]; top = base[t]
        pr2 = pr.clone(); pr2[top] = 0; alt = int(pr2.argmax()); p2 = float(pr2[alt])
        if p2 >= CFG["MIN_ALT_P"]:
            cand.append(dict(gi=gi, qi=gt_ids[gi], t=t, L=len(base), top=top, alt=alt, p1=float(pr[top]), p2=p2,
                             entropy=float(-(pr * torch.log(pr.clamp_min(1e-12))).sum()),
                             top_str=tok.decode([top]), alt_str=tok.decode([alt])))
    if len(cand) > CFG["MAX_POS_PER_Q"]:
        cand = [cand[i] for i in sorted(rng.choice(len(cand), CFG["MAX_POS_PER_Q"], replace=False))]
    for c in cand: cand_rows.append(c); H.append(hs[c["t"]])
cands = pd.DataFrame(cand_rows); H = np.asarray(H, dtype=np.float32)
log(f"{len(cands)} candidate positions over {cands.gi.nunique()} ground truth questions")

res = []
done_q = []
for gi, d in cands.groupby("gi"):
    if hours() > CFG["BUDGET_H"] - CFG["RESERVE_H"]:
        log("time budget reached, stopping ground truth reruns"); break
    g = gt[gi]; jobs, meta = [], []
    for ci, c in d.iterrows():
        for arm, forced in (("top", c.top), ("alt", c.alt)):
            prefix = g["pids"] + g["base"][:c.t] + [int(forced)]
            for s in range(CFG["S"]):
                jobs.append(prefix); meta.append((ci, arm, s, c.t, int(forced)))
    outs = generate(jobs, sample=True)
    for (ci, arm, s, t, forced), o in zip(meta, outs):
        a = extract(tok.decode(g["base"][:t] + [forced] + o, skip_special_tokens=True))
        res.append(dict(ci=ci, arm=arm, s=s, answer=a, right=int(a == g["gold"])))
    done_q.append(gi)
    log(f"ground truth question {len(done_q)}/{cands.gi.nunique()} done")
    pd.DataFrame(res).to_csv(f"{OUT}/reruns.csv", index=False)
res = pd.DataFrame(res, columns=["ci", "arm", "s", "answer", "right"])
if res.empty:
    log("no ground truth reruns finished, nothing to analyse"); sys.exit(0)
keep = cands.gi.isin(done_q).values
cands, H = cands[keep].reset_index(drop=True), H[keep]
res = res[res.ci.isin(np.where(keep)[0])]
remap = {old: new for new, old in enumerate(np.where(keep)[0])}
res["ci"] = res.ci.map(remap)

def theta(df):
    g = df.groupby(["ci", "arm"]).right.mean().unstack()
    return g["alt"] - g["top"]
def tvd(df):
    out = {}
    for ci, d in df.groupby("ci"):
        pa = d[d.arm == "alt"].answer.fillna("none").value_counts(normalize=True)
        pt = d[d.arm == "top"].answer.fillna("none").value_counts(normalize=True)
        out[ci] = 0.5 * sum(abs(pa.get(x, 0) - pt.get(x, 0)) for x in set(pa.index) | set(pt.index))
    return pd.Series(out)
half = CFG["S"] // 2
cands["theta"] = theta(res); cands["theta_h1"] = theta(res[res.s < half]); cands["theta_h2"] = theta(res[res.s >= half])
cands["tvd"] = tvd(res)
cands["fork_right"] = (cands.theta.abs() >= CFG["FORK_THETA"]).astype(int)
cands["fork_answer"] = (cands.tvd >= CFG["FORK_TVD"]).astype(int)

# ---------------------------------------------------------------- stage 4, analysis
from scipy.stats import spearmanr
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

def auc(y, s):
    y, s = np.asarray(y), np.asarray(s, dtype=float); ok = ~np.isnan(s)
    y, s = y[ok], s[ok]
    return float(roc_auc_score(y, s)) if 0 < y.sum() < len(y) else float("nan")
def within_q_auc(df, y, s):
    v = [auc(d[y].values, d[s].values) for _, d in df.groupby("gi")]
    v = [x for x in v if x == x]
    return (float(np.mean(v)) if v else float("nan")), len(v)
def spear(a, b):
    r = spearmanr(a, b, nan_policy="omit").correlation
    return float(r) if r == r else float("nan")

report = dict(config=CFG, kill=KILL, hours=round(hours(), 2), n_screened=len(screened),
              screen_accuracy=float(accs.mean()), n_gt_questions=int(cands.gi.nunique()),
              n_positions=int(len(cands)), n_free_rows=int(len(nat)))
r_half = spear(cands.theta_h1, cands.theta_h2)
report["A4_split_half_r"] = r_half
report["A4_reliability"] = 2 * r_half / (1 + r_half) if r_half == r_half and r_half > -1 else float("nan")
verdict = {"A4 labels reliable": report["A4_reliability"] >= KILL["A4_min_reliability"]}

LOGIT_X = np.c_[cands.entropy, cands.p1, cands.p2, np.log(cands.p1), np.log(cands.p2), cands.p1 - cands.p2, cands.t / cands.L]
def oof_probe(X, y, pca):
    groups = cands.gi.values; scores = np.full(len(y), np.nan)
    for tr, te in GroupKFold(min(5, len(np.unique(groups)))).split(X, y, groups):
        if y[tr].sum() in (0, len(tr)): continue
        steps = [StandardScaler()] + ([PCA(min(CFG["PCA_DIM"], len(tr) - 1), random_state=0)] if pca else [])
        clf = make_pipeline(*steps, LogisticRegression(C=0.1, class_weight="balanced", max_iter=3000))
        scores[te] = clf.fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
    return scores

# free data detectors, trained only on questions outside the ground truth set
if len(nat) > 50 and nat.D.nunique() == 2:
    pca = make_pipeline(StandardScaler(), PCA(min(CFG["PCA_DIM"], len(nat) - 1), random_state=0)).fit(NX)
    Zn, Zg = pca.transform(NX), pca.transform(H)
    Y, D, E = nat.Y.values.astype(float), nat.D.values.astype(float), nat.e.values
    # DML. m(X) cross fitted by question, e known exactly from the softmax
    m = np.zeros(len(Y))
    for tr, te in GroupKFold(min(5, nat.qi.nunique())).split(Zn, Y, nat.qi.values):
        m[te] = HistGradientBoostingRegressor(max_iter=200, max_depth=4).fit(Zn[tr], Y[tr]).predict(Zn[te])
    rd = D - E
    dml = HistGradientBoostingRegressor(max_iter=300, max_depth=3, learning_rate=0.05, min_samples_leaf=200)
    dml.fit(Zn, (Y - m) / rd, sample_weight=rd ** 2)
    cands["theta_dml"] = dml.predict(Zg)
    # plain T learner, ignores the known chances
    t1 = HistGradientBoostingClassifier(max_iter=200, max_depth=4).fit(Zn[D == 1], Y[D == 1])
    t0 = HistGradientBoostingClassifier(max_iter=200, max_depth=4).fit(Zn[D == 0], Y[D == 0])
    cands["theta_tl"] = t1.predict_proba(Zg)[:, 1] - t0.predict_proba(Zg)[:, 1]
    report["free_data_average_effect_dml"] = float(np.mean(((Y - m) * rd).sum() / (rd ** 2).sum()))
    report["free_data_naive_gap"] = float(Y[D == 1].mean() - Y[D == 0].mean())
else:
    cands["theta_dml"] = np.nan; cands["theta_tl"] = np.nan

for label in ["fork_right", "fork_answer"]:
    y = cands[label].values
    cands[f"s_hidden_{label}"] = oof_probe(H, y, True)
    cands[f"s_logit_{label}"] = oof_probe(LOGIT_X, y, False)
    r = dict(fork_share=float(y.mean()), n_forks=int(y.sum()),
             entropy_auc=auc(y, cands.entropy), hidden_probe_auc=auc(y, cands[f"s_hidden_{label}"]),
             logit_probe_auc=auc(y, cands[f"s_logit_{label}"]),
             dml_free_auc=auc(y, cands.theta_dml.abs()), tlearner_free_auc=auc(y, cands.theta_tl.abs()))
    for name, col in [("entropy", "entropy"), ("hidden_probe", f"s_hidden_{label}"), ("logit_probe", f"s_logit_{label}")]:
        r[f"{name}_auc_within_q"], r["n_q_with_both"] = within_q_auc(cands, label, col)
    cands["_dml"], cands["_tl"] = cands.theta_dml.abs(), cands.theta_tl.abs()
    r["dml_free_auc_within_q"], _ = within_q_auc(cands, label, "_dml")
    r["tlearner_free_auc_within_q"], _ = within_q_auc(cands, label, "_tl")
    report[label] = r
report["spearman_theta"] = dict(dml_free=spear(cands.theta_dml, cands.theta), tlearner_free=spear(cands.theta_tl, cands.theta),
                                minus_entropy=spear(-cands.entropy, cands.theta))
fr = report["fork_right"]
verdict["A1 forks exist and are rare"] = KILL["A1_min_fork_share"] <= fr["fork_share"] <= KILL["A1_max_fork_share"]
verdict["A2 entropy does not already find forks"] = fr["entropy_auc"] == fr["entropy_auc"] and fr["entropy_auc"] < KILL["A2_max_entropy_auc"]
verdict["A3 hidden state beats logits on unseen questions"] = bool(
    fr["hidden_probe_auc"] >= KILL["A3_min_hidden_auc"]
    and fr["hidden_probe_auc"] - fr["logit_probe_auc"] >= KILL["A3_min_auc_gain"]
    and fr["hidden_probe_auc_within_q"] > fr["logit_probe_auc_within_q"])
verdict["B free data DML detector beats entropy on unseen questions"] = bool(
    fr["dml_free_auc"] - fr["entropy_auc"] >= KILL["B_min_auc_gain_over_entropy"])
verdict["B2 DML beats the plain T learner"] = bool(fr["dml_free_auc"] > fr["tlearner_free_auc"])
report["verdict"] = {k: bool(v) for k, v in verdict.items()}
report["hours"] = round(hours(), 2)
cands.drop(columns=["_dml", "_tl"]).to_csv(f"{OUT}/candidates.csv", index=False)
with open(f"{OUT}/report.json", "w") as f: json.dump(report, f, indent=2, default=float)
print(json.dumps(report, indent=2, default=float))
print("\nVERDICT")
for k, v in verdict.items(): print(f"  {'PASS' if v else 'FAIL'}  {k}")

try:
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    gi = cands.groupby("gi").fork_right.sum().idxmax()
    d = cands[cands.gi == gi].sort_values("t")
    fig, ax = plt.subplots(figsize=(11, 3.5))
    ax.bar(d.t, d.theta, color=["#c0392b" if v <= -CFG["FORK_THETA"] else "#1e7d32" if v >= CFG["FORK_THETA"] else "#999" for v in d.theta])
    ax.plot(d.t, d.theta_dml, "b^", label="DML detector from free data")
    ax2 = ax.twinx(); ax2.plot(d.t, d.entropy, "k.--", lw=1, label="entropy"); ax2.set_ylabel("entropy")
    ax.set_xlabel("token position"); ax.set_ylabel("theta (2nd minus top, share right)"); ax.legend(loc="lower left")
    for _, r in d[d.fork_right == 1].iterrows():
        ax.annotate(f"{r.top_str!r}->{r.alt_str!r}", (r.t, r.theta), fontsize=8, rotation=30)
    plt.tight_layout(); plt.savefig(f"{OUT}/fork_map.png", dpi=120)
except Exception as ex:
    log(f"plot skipped: {ex}")
log("done")
