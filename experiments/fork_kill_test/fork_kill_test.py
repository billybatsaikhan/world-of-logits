# %% [markdown]
# # Fork kill test
# Smallest experiment that can break the fork research. It tests 4 assumptions on Qwen3 0.6B and GSM8K.
#
# - **A1** Forks exist and are rare among the tokens where the model hesitates.
# - **A2** Token entropy does not already find the forks.
# - **A3** The hidden state predicts forks on unseen questions better than logit features do.
# - **A4** The ground truth fork labels are reliable enough to learn from.
#
# A fork is a token position where forcing the 2nd most likely token instead of the top token changes
# the share of right final answers by at least 0.5 (label "fork_right"). A 2nd label, "fork_answer",
# marks positions where the swap changes which final answer comes out (total variation distance >= 0.5).
# Pass and fail thresholds are fixed below, before the run.

# %%
import os, subprocess, sys
def _needs_install():
    try:
        import transformers, datasets  # noqa: F401
        major, minor = (int(x) for x in transformers.__version__.split(".")[:2])
        return (major, minor) < (4, 51)
    except Exception:
        return True
if not os.environ.get("FORK_SMOKE") and _needs_install():
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "transformers>=4.51", "datasets"], check=False)

# %%
import os, re, json, time, random
import numpy as np, pandas as pd, torch

CFG = dict(
    MODEL="Qwen/Qwen3-0.6B",
    POOL_CHUNK=60,        # questions screened per round
    MAX_POOL=300,         # stop screening after this many questions
    FREE_SAMPLES=8,       # free answers per question to measure its accuracy
    ACC_LO=0.25, ACC_HI=0.75,
    N_QUESTIONS=20,       # uncertain questions kept
    MIN_ALT_P=0.05,       # 2nd token must have at least this chance (Forking Paths cutoff)
    MAX_POS_PER_Q=25,     # cap on candidate positions per answer
    S=10,                 # forced reruns per arm per position
    MAX_NEW=320, TEMP=0.7, BATCH=96,
    LAYERS=(14, -1),      # hidden layers concatenated as the probe input
    PCA_DIM=32, SEED=0,
    FORK_THETA=0.5, FORK_TVD=0.5,
)
# Kill thresholds, fixed before the run
KILL = dict(
    A4_min_reliability=0.5,          # Spearman Brown corrected split half correlation of theta
    A1_min_fork_share=0.02, A1_max_fork_share=0.30,
    A2_max_entropy_auc=0.80,
    A3_min_auc_gain=0.05,            # hidden state probe AUC minus logit probe AUC, unseen questions
    A3_min_hidden_auc=0.60,          # and the hidden state probe must clearly beat a coin flip
)
OUT = "/kaggle/working" if os.path.isdir("/kaggle/working") else "."
SMOKE = bool(os.environ.get("FORK_SMOKE"))
if SMOKE:
    CFG.update(FORK_THETA=float(os.environ.get("SMOKE_THETA", 0.5)), N_QUESTIONS=8, POOL_CHUNK=20, FREE_SAMPLES=2, MAX_POS_PER_Q=6, S=4, MAX_NEW=24, BATCH=16, LAYERS=(8, -1))
random.seed(CFG["SEED"]); np.random.seed(CFG["SEED"]); torch.manual_seed(CFG["SEED"])
T0 = time.time()
def log(msg): print(f"[{(time.time()-T0)/60:6.1f} min] {msg}", flush=True)

# %%
def load_model(name):
    from transformers import AutoTokenizer, AutoModelForCausalLM
    tok = AutoTokenizer.from_pretrained(name)
    tok.padding_side = "left"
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

def prompt_ids(q):
    msgs = [{"role": "user", "content": q.strip() + "\n\nSolve this step by step in a few short lines. "
             "End with a final line of the form 'Answer: <number>'."}]
    text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    return tok(text, add_special_tokens=False).input_ids

with torch.no_grad():
    probe_logits = model(torch.tensor([prompt_ids("What is 2 + 3?")], device=DEV)).logits
if not torch.isfinite(probe_logits).all():
    log("fp16 gave non finite logits, reloading in float32")
    model = model.float()
log(f"model ready on {DEV}, dtype {next(model.parameters()).dtype}")

# %%
NUM = re.compile(r"-?\d[\d,]*(?:\.\d+)?")
def norm(s):
    if s is None: return None
    s = s.replace(",", "").replace("$", "").strip().rstrip(".")
    try:
        v = float(s)
    except ValueError:
        return None
    return str(int(round(v))) if abs(v - round(v)) < 1e-9 else f"{v:.4f}"

def extract(text):
    m = re.search(r"Answer\s*[:：]\s*\$?\s*(-?[\d,]*\.?\d+)", text)
    if m: return norm(m.group(1))
    nums = NUM.findall(text)
    return norm(nums[-1]) if nums else None

@torch.no_grad()
def generate(prefixes, sample=True):
    """Continue every prefix to an end token. Returns the new token ids of each prefix."""
    outs = [None] * len(prefixes)
    order = sorted(range(len(prefixes)), key=lambda i: len(prefixes[i]))
    for b in range(0, len(order), CFG["BATCH"]):
        idx = order[b:b + CFG["BATCH"]]
        L = max(len(prefixes[i]) for i in idx)
        ids = torch.full((len(idx), L), PAD, dtype=torch.long)
        mask = torch.zeros((len(idx), L), dtype=torch.long)
        for r, i in enumerate(idx):
            p = prefixes[i]
            ids[r, L - len(p):] = torch.tensor(p)
            mask[r, L - len(p):] = 1
        kw = dict(do_sample=True, temperature=CFG["TEMP"], top_p=1.0, top_k=0) if sample else \
             dict(do_sample=False, temperature=None, top_p=None, top_k=None)
        g = model.generate(input_ids=ids.to(DEV), attention_mask=mask.to(DEV), max_new_tokens=CFG["MAX_NEW"],
                           pad_token_id=PAD, eos_token_id=list(EOS), **kw)
        for r, i in enumerate(idx):
            new = g[r, L:].tolist()
            cut = next((k for k, x in enumerate(new) if x in EOS), len(new))
            outs[i] = new[:cut]
    return outs

# %% [markdown]
# ## Step 1. Keep questions where the model is right 25% to 75% of the time

# %%
questions = load_questions()
kept, screened, n_tok = [], 0, 0
while len(kept) < CFG["N_QUESTIONS"] and screened < min(CFG["MAX_POOL"], len(questions)):
    chunk = questions[screened:screened + CFG["POOL_CHUNK"]]
    screened += len(chunk)
    pids = [prompt_ids(q) for q, _ in chunk]
    jobs = [p for p in pids for _ in range(CFG["FREE_SAMPLES"])]
    t_start = time.time()
    outs = generate(jobs, sample=True)
    n_new = sum(len(o) for o in outs); n_tok += n_new
    log(f"screened {screened} questions, {n_new/(time.time()-t_start):.0f} new tokens per second")
    for qi, ((q, gold), p) in enumerate(zip(chunk, pids)):
        ans = [extract(tok.decode(o, skip_special_tokens=True)) for o in
               outs[qi * CFG["FREE_SAMPLES"]:(qi + 1) * CFG["FREE_SAMPLES"]]]
        acc = float(np.mean([a == norm(gold) for a in ans]))
        if SMOKE or CFG["ACC_LO"] <= acc <= CFG["ACC_HI"]:
            kept.append(dict(q=q, gold=norm(gold), pids=p, free_acc=acc))
kept = kept[:CFG["N_QUESTIONS"]]
log(f"kept {len(kept)} uncertain questions out of {screened} screened")

# %% [markdown]
# ## Step 2. Greedy answer, token chances and hidden states at every position

# %%
greedy = generate([k["pids"] for k in kept], sample=False)
rows, H = [], []
rng = np.random.default_rng(CFG["SEED"])
with torch.no_grad():
    for qi, (k, base) in enumerate(zip(kept, greedy)):
        P, L = len(k["pids"]), len(base)
        if L < 2: continue
        out = model(torch.tensor([k["pids"] + base], device=DEV), output_hidden_states=True)
        probs = out.logits[0, P - 1:P - 1 + L].float().softmax(-1)
        hs = np.concatenate([out.hidden_states[l][0, P - 1:P - 1 + L].float().cpu().numpy()
                             for l in CFG["LAYERS"]], axis=1)
        k["base"] = base
        k["greedy_right"] = extract(tok.decode(base, skip_special_tokens=True)) == k["gold"]
        cand = []
        for t in range(L):
            pr = probs[t]
            top = base[t]
            pr2 = pr.clone(); pr2[top] = 0
            alt = int(pr2.argmax()); p2 = float(pr2[alt])
            if p2 >= CFG["MIN_ALT_P"] or SMOKE:
                ent = float(-(pr * torch.log(pr.clamp_min(1e-12))).sum())
                cand.append(dict(qi=qi, t=t, L=L, top=top, alt=alt, p1=float(pr[top]), p2=p2, entropy=ent,
                                 top_str=tok.decode([top]), alt_str=tok.decode([alt])))
        if len(cand) > CFG["MAX_POS_PER_Q"]:
            pick = sorted(rng.choice(len(cand), CFG["MAX_POS_PER_Q"], replace=False))
            cand = [cand[i] for i in pick]
        for c in cand:
            rows.append(c); H.append(hs[c["t"]])
cands = pd.DataFrame(rows)
H = np.asarray(H, dtype=np.float32)
log(f"{len(cands)} candidate positions over {cands.qi.nunique()} questions, "
    f"{cands.groupby('qi').size().mean():.1f} per answer")

# %% [markdown]
# ## Step 3. Ground truth. Force the top token 10 times and the 2nd token 10 times at every candidate

# %%
jobs, meta = [], []
for ci, c in cands.iterrows():
    k = kept[c.qi]
    for arm, forced in (("top", c.top), ("alt", c.alt)):
        prefix = k["pids"] + k["base"][:c.t] + [int(forced)]
        for s in range(CFG["S"]):
            jobs.append(prefix); meta.append((ci, arm, s))
log(f"running {len(jobs)} forced reruns")
t_start = time.time()
outs = generate(jobs, sample=True)
log(f"reruns done, {sum(len(o) for o in outs)/(time.time()-t_start):.0f} new tokens per second")

res = []
for (ci, arm, s), o in zip(meta, outs):
    c = cands.loc[ci]; k = kept[c.qi]
    forced = c.top if arm == "top" else c.alt
    text = tok.decode(k["base"][:c.t] + [int(forced)] + o, skip_special_tokens=True)
    a = extract(text)
    res.append(dict(ci=ci, arm=arm, s=s, answer=a, right=int(a == k["gold"])))
res = pd.DataFrame(res)
res.to_csv(f"{OUT}/reruns.csv", index=False)

def theta(df):
    g = df.groupby(["ci", "arm"]).right.mean().unstack()
    return g["alt"] - g["top"]

def tvd(df):
    out = {}
    for ci, d in df.groupby("ci"):
        pa = d[d.arm == "alt"].answer.fillna("none").value_counts(normalize=True)
        pt = d[d.arm == "top"].answer.fillna("none").value_counts(normalize=True)
        keys = set(pa.index) | set(pt.index)
        out[ci] = 0.5 * sum(abs(pa.get(x, 0) - pt.get(x, 0)) for x in keys)
    return pd.Series(out)

half = CFG["S"] // 2
cands["theta"] = theta(res)
cands["theta_h1"] = theta(res[res.s < half])
cands["theta_h2"] = theta(res[res.s >= half])
cands["tvd"] = tvd(res)
cands["fork_right"] = (cands.theta.abs() >= CFG["FORK_THETA"]).astype(int)
cands["fork_answer"] = (cands.tvd >= CFG["FORK_TVD"]).astype(int)
cands.to_csv(f"{OUT}/candidates.csv", index=False)
np.save(f"{OUT}/hidden_states.npy", H)

# %% [markdown]
# ## Step 4. The 4 kill tests

# %%
from scipy.stats import spearmanr
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

def safe_auc(y, s):
    return float(roc_auc_score(y, s)) if 0 < y.sum() < len(y) else float("nan")

def within_q_auc(df, y, s):
    vals = [safe_auc(d[y].values, d[s].values) for _, d in df.groupby("qi")]
    vals = [v for v in vals if v == v]
    return (float(np.mean(vals)) if vals else float("nan")), len(vals)

LOGIT_COLS = ["entropy", "p1", "p2"]
cands["logp1"], cands["logp2"] = np.log(cands.p1), np.log(cands.p2)
cands["gap"], cands["rel_pos"] = cands.p1 - cands.p2, cands.t / cands.L
LOGIT_X = cands[LOGIT_COLS + ["logp1", "logp2", "gap", "rel_pos"]].values

def oof_probe(X, y, pca):
    """Out of fold scores, every fold tests on questions the probe never saw."""
    groups = cands.qi.values
    n_folds = min(5, len(np.unique(groups)))
    scores = np.full(len(y), np.nan)
    for tr, te in GroupKFold(n_folds).split(X, y, groups):
        if y[tr].sum() == 0 or y[tr].sum() == len(tr): continue
        steps = [StandardScaler()] + ([PCA(min(CFG["PCA_DIM"], len(tr) - 1), random_state=0)] if pca else [])
        clf = make_pipeline(*steps, LogisticRegression(C=0.1, class_weight="balanced", max_iter=2000))
        clf.fit(X[tr], y[tr])
        scores[te] = clf.predict_proba(X[te])[:, 1]
    return scores

report = {"n_questions": int(cands.qi.nunique()), "n_positions": int(len(cands)),
          "greedy_accuracy": float(np.mean([k.get("greedy_right", False) for k in kept])),
          "minutes": round((time.time() - T0) / 60, 1)}

r_half = spearmanr(cands.theta_h1, cands.theta_h2, nan_policy="omit").correlation
r_full = 2 * r_half / (1 + r_half) if r_half == r_half and r_half > -1 else float("nan")
report["A4_split_half_r"], report["A4_reliability"] = float(r_half), float(r_full)
verdict = {"A4 labels reliable": r_full >= KILL["A4_min_reliability"]}

for label in ["fork_right", "fork_answer"]:
    y = cands[label].values
    share = float(y.mean())
    cands[f"s_hidden_{label}"] = oof_probe(H, y, pca=True)
    cands[f"s_logit_{label}"] = oof_probe(LOGIT_X, y, pca=False)
    ok = ~np.isnan(cands[f"s_hidden_{label}"]) & ~np.isnan(cands[f"s_logit_{label}"])
    r = dict(fork_share=share, n_forks=int(y.sum()),
             entropy_auc=safe_auc(y, cands.entropy.values),
             hidden_auc=safe_auc(y[ok], cands.loc[ok, f"s_hidden_{label}"].values),
             logit_auc=safe_auc(y[ok], cands.loc[ok, f"s_logit_{label}"].values))
    r["entropy_auc_within_q"], r["n_q_with_both"] = within_q_auc(cands, label, "entropy")
    r["hidden_auc_within_q"], _ = within_q_auc(cands[ok], label, f"s_hidden_{label}")
    r["logit_auc_within_q"], _ = within_q_auc(cands[ok], label, f"s_logit_{label}")
    report[label] = r
    if label == "fork_right":
        verdict["A1 forks exist and are rare"] = KILL["A1_min_fork_share"] <= share <= KILL["A1_max_fork_share"]
        verdict["A2 entropy does not already find forks"] = r["entropy_auc"] == r["entropy_auc"] and r["entropy_auc"] < KILL["A2_max_entropy_auc"]
        verdict["A3 hidden state beats logits on unseen questions"] = (
            r["hidden_auc"] >= KILL["A3_min_hidden_auc"]
            and r["hidden_auc"] - r["logit_auc"] >= KILL["A3_min_auc_gain"]
            and r["hidden_auc_within_q"] > r["logit_auc_within_q"])

report["verdict"] = {k: bool(v) for k, v in verdict.items()}
cands.to_csv(f"{OUT}/candidates.csv", index=False)
with open(f"{OUT}/report.json", "w") as f: json.dump(report, f, indent=2)
print(json.dumps(report, indent=2))
print("\nVERDICT")
for k, v in verdict.items(): print(f"  {'PASS' if v else 'FAIL'}  {k}")
print("  OVERALL:", "go to phase 2 (cheap DML labels)" if all(verdict.values()) else "stop, see the failed assumption")

# %% [markdown]
# ## Fork map of the question with the most forks

# %%
import matplotlib.pyplot as plt
qi = cands.groupby("qi").fork_right.sum().idxmax()
d = cands[cands.qi == qi].sort_values("t")
fig, ax = plt.subplots(figsize=(11, 3.5))
ax.bar(d.t, d.theta, color=["#c0392b" if v <= -CFG["FORK_THETA"] else "#1e7d32" if v >= CFG["FORK_THETA"] else "#999" for v in d.theta])
ax2 = ax.twinx(); ax2.plot(d.t, d.entropy, "k.--", lw=1); ax2.set_ylabel("entropy")
ax.set_xlabel("token position"); ax.set_ylabel("theta (alt minus top, share right)")
ax.set_title(f"Question {qi}: forks are red or green bars, dashed line is entropy")
for _, r in d[d.fork_right == 1].iterrows():
    ax.annotate(f"{r.top_str!r}->{r.alt_str!r}", (r.t, r.theta), fontsize=8, rotation=30)
plt.tight_layout(); plt.savefig(f"{OUT}/fork_map.png", dpi=120); plt.show()
log("done")
