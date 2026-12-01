"""Fine-tune HumBERT to tag Ops Learning records with PER components.

Steps (run in order):

  python models/tag_learnings.py split   # fix the train / val / reserve split
  python models/tag_learnings.py train   # fine-tune, score the reserve, tag all

Split
  Records are split by appeal (all learnings from one appeal land in the same
  set), because learnings from the same document are often near-duplicates and
  a random split would leak them into the reserve.
    train    ~70%  used to fine-tune
    val      ~10%  used to pick the best epoch and the tagging threshold
    reserve  ~20%  never seen during training; used only to measure accuracy
  The split is written to data/big/humbert/split.json and reused on every run.

Train
  nlp-thedeep/humbert (masked LM) gets a 37-way multi-label classification head
  for per_component_validated and is fine-tuned end to end.

  Two fixes for rare components (which the plain model never predicted):
    pos_weight            the loss counts a missed tag on a rare component more
                          heavily (weight sqrt(negatives / positives), capped)
    per-component cutoff  each component gets its own tagging threshold, tuned
                          on val; components with too few val examples use the
                          shared threshold instead

Outputs (data/big/humbert/)
  split.json             record ids in each set
  reserve_metrics.json   accuracy on the reserve, overall and per component
  per_tagged.jsonl       every record: validated PER tags, HumBERT PER tags
                         with scores, and which set it was in
  (model weights and thresholds.json: models/humbert-per/)
"""

import csv
import json
import sys
from pathlib import Path

import numpy as np

# ---------------------------------------------------------------- config

# Paths (all relative to the repo root)
ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "big" / "learnings.jsonl"            # one Ops Learning record per line
LOOKUP = ROOT / "data" / "lookups" / "per_components.csv"   # PER component id -> code / title / area
OUT = ROOT / "data" / "big" / "humbert"                     # split, metrics and tagged output
MODEL_OUT = ROOT / "models" / "humbert-per"                 # fine-tuned weights (git-ignored)
BASE = "nlp-thedeep/humbert"                                # pretrained model on Hugging Face
FIELD = "per_component_validated"                           # label field: list of PER component ids

# Training settings
SEED = 0        # fixes the split and weight initialisation so runs are repeatable
MAX_LEN = 256   # max tokens per learning; longer text is cut off
BATCH = 16      # learnings per training step
EPOCHS = 4      # full passes over the training set
LR = 3e-5       # peak learning rate (warms up, then decays linearly to 0)

# Rare-component handling
POS_WEIGHT_POWER = 0.5   # pos_weight = (negatives / positives) ** this; 0.5 = square root,
                         # 1 = full ratio (can reach ~2000 here, which makes training unstable)
POS_WEIGHT_MAX = 30.0    # cap so the very rarest components don't dominate the loss
THR_GRID = np.round(np.arange(0.05, 0.96, 0.05), 2)  # candidate thresholds to try on val
MIN_VAL_SUPPORT = 5      # components with fewer val examples than this use the shared
                         # threshold, since tuning on 1-4 examples would just be noise
SELECT_BY = "macro_f1"   # val metric used to pick the best epoch ("macro_f1" or "micro_f1")


def load_records():
    """Load learnings that have both some text and at least one validated PER tag."""
    recs = [json.loads(l) for l in open(DATA, encoding="utf-8")]
    for r in recs:
        # Prefer the validated English text, then fall back to other versions
        r["_text"] = (r.get("learning_validated_en") or r.get("learning_en")
                      or r.get("learning_validated") or "").strip()
    return [r for r in recs if r["_text"] and r[FIELD]]


def load_components():
    """Return {component id: row from per_components.csv}."""
    with open(LOOKUP, encoding="utf-8") as f:
        return {int(r["id"]): r for r in csv.DictReader(f)}


# ---------------------------------------------------------------- split

def split():
    """Assign each appeal to train / val / reserve and save record ids to split.json."""
    recs = load_records()

    # Shuffle the appeals (not the records) so one appeal never spans two sets
    rng = np.random.default_rng(SEED)
    appeals = sorted({r["appeal"] for r in recs})
    rng.shuffle(appeals)

    # First 20% of shuffled appeals -> reserve, next 10% -> val, rest -> train
    n = len(appeals)
    sets = {a: ("reserve" if i < 0.2 * n else "val" if i < 0.3 * n else "train")
            for i, a in enumerate(appeals)}

    # Every record goes to the set its appeal was assigned to
    out = {"seed": SEED, "by": "appeal", "train": [], "val": [], "reserve": []}
    for r in recs:
        out[sets[r["appeal"]]].append(r["id"])
    OUT.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(OUT / "split.json", "w"), indent=1)

    # Print a summary so you can check the sets look sensible
    for s in ("train", "val", "reserve"):
        ids = set(out[s])
        sub = [r for r in recs if r["id"] in ids]
        comps = {c for r in sub for c in r[FIELD]}
        print(f"{s:8} {len(sub):6} learnings  "
              f"{len({r['appeal'] for r in sub}):5} appeals  {len(comps)} components present")


# ---------------------------------------------------------------- metrics

def metrics(Y, P, thr, ids, comps):
    """Score predictions against the validated tags.

    Y     (records x components) 0/1 matrix of validated tags
    P     (records x components) model scores between 0 and 1
    thr   a component is predicted when its score >= thr; either one number
          shared by all components, or an array with one threshold per column
    ids   component id for each column of Y / P
    comps component lookup, used to label the per-component results
    """
    from sklearn.metrics import f1_score, precision_score, recall_score

    thr = np.broadcast_to(np.asarray(thr, dtype=float), (P.shape[1],))  # one per column

    # Turn scores into 0/1 tags, and always keep each record's top-scoring tag
    pred = (P >= thr).astype(int)
    pred[np.arange(len(P)), P.argmax(1)] = 1  # never leave a record untagged

    # Precision / recall / F1 for each component that appears in Y
    per = []
    for k, i in enumerate(ids):
        sup = int(Y[:, k].sum())  # support: how many records truly have this tag
        if sup == 0:
            continue
        c = comps[i]
        per.append({"id": i, "code": c["component_code"], "title": c["title"],
                    "area": c["area_title"], "support": sup,
                    "threshold": float(thr[k]),
                    "predicted": int(pred[:, k].sum()),
                    "precision": float(precision_score(Y[:, k], pred[:, k], zero_division=0)),
                    "recall": float(recall_score(Y[:, k], pred[:, k], zero_division=0)),
                    "f1": float(f1_score(Y[:, k], pred[:, k], zero_division=0))})

    top1 = P.argmax(1)
    return {
        "n": int(len(Y)),
        "threshold_range": [float(thr.min()), float(thr.max())],
        # is the single highest-scoring tag one of the validated tags?
        "top1_accuracy": float(Y[np.arange(len(Y)), top1].mean()),
        # are the predicted tags exactly the validated tags?
        "exact_match": float((Y == pred).all(1).mean()),
        # micro = pooled over every tag, so common components dominate
        "micro_precision": float(precision_score(Y, pred, average="micro", zero_division=0)),
        "micro_recall": float(recall_score(Y, pred, average="micro", zero_division=0)),
        "micro_f1": float(f1_score(Y, pred, average="micro", zero_division=0)),
        # macro = average of per-component F1, so every component counts equally
        "macro_f1": float(np.mean([p["f1"] for p in per])),
        "per_component": sorted(per, key=lambda p: -p["support"]),
    }


def _f1(y, p):
    """Quick F1 for 0/1 arrays (a column, or a whole matrix for micro-F1)."""
    tp = (y * p).sum()
    denom = y.sum() + p.sum()
    return 2 * tp / denom if denom else 0.0


def tune_thresholds(Y, P):
    """Pick a tagging threshold per component on val.

    Returns (per-component thresholds, shared threshold). The shared threshold is
    the one that maximises micro-F1 across all components; it is used for any
    component with fewer than MIN_VAL_SUPPORT val examples, or whose F1 is 0 at
    every threshold.
    """
    shared = max(THR_GRID, key=lambda t: _f1(Y, P >= t))
    thr = np.full(Y.shape[1], shared, dtype=float)
    for k in range(Y.shape[1]):
        if Y[:, k].sum() < MIN_VAL_SUPPORT:
            continue
        f1s = [_f1(Y[:, k], P[:, k] >= t) for t in THR_GRID]
        if max(f1s) > 0:
            thr[k] = THR_GRID[int(np.argmax(f1s))]
    return thr, float(shared)


# ---------------------------------------------------------------- train

def train():
    """Fine-tune HumBERT, keep the best epoch, score the reserve and tag every record."""
    # Heavy imports live here so `split` runs without torch installed
    import torch
    from torch.utils.data import DataLoader
    from tqdm.auto import tqdm
    from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                              get_linear_schedule_with_warmup)

    torch.manual_seed(SEED)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("device:", device)

    # ---- data
    recs = load_records()
    comps = load_components()
    sp = json.load(open(OUT / "split.json"))
    which = {i: s for s in ("train", "val", "reserve") for i in sp[s]}  # record id -> set

    # One column per PER component that appears in the data
    ids = sorted({c for r in recs for c in r[FIELD]})
    col = {i: k for k, i in enumerate(ids)}  # component id -> column

    # Y[n, k] = 1 if record n is tagged with component ids[k]
    Y = np.zeros((len(recs), len(ids)), dtype=np.float32)
    for n, r in enumerate(recs):
        for c in r[FIELD]:
            Y[n, col[c]] = 1

    # Row numbers (positions in recs) belonging to each set
    idx = {s: [n for n, r in enumerate(recs) if which.get(r["id"]) == s]
           for s in ("train", "val", "reserve")}

    # ---- pos_weight: how much more a missed tag counts than a wrong one, per component.
    # Computed on train only. A component on 1 in 100 records gets sqrt(99) ~ 10.
    pos = Y[idx["train"]].sum(0)
    neg = len(idx["train"]) - pos
    pos_weight = np.minimum((neg / np.maximum(pos, 1)) ** POS_WEIGHT_POWER, POS_WEIGHT_MAX)
    print(f"pos_weight range {pos_weight.min():.1f}-{pos_weight.max():.1f} "
          f"({int((pos_weight >= POS_WEIGHT_MAX).sum())} components at the cap)")

    # ---- model: HumBERT plus a fresh classification head, one output per component.
    # Each output gets its own sigmoid, so a record can have several tags at once.
    tok = AutoTokenizer.from_pretrained(BASE)
    model = AutoModelForSequenceClassification.from_pretrained(
        BASE, num_labels=len(ids), problem_type="multi_label_classification",
        id2label={k: comps[i]["component_code"] for k, i in enumerate(ids)},
        label2id={comps[i]["component_code"]: k for k, i in enumerate(ids)},
    ).to(device)

    def collate(rows):
        """Turn a list of row numbers into a tokenised batch with labels."""
        enc = tok([recs[n]["_text"] for n in rows], padding=True, truncation=True,
                  max_length=MAX_LEN, return_tensors="pt")
        enc["labels"] = torch.tensor(Y[rows])
        return enc

    @torch.no_grad()
    def predict(rows, desc="predicting"):
        """Return a (len(rows) x components) array of scores between 0 and 1."""
        model.eval()
        out = []
        for b in tqdm(DataLoader(rows, batch_size=64, collate_fn=collate),
                      desc=desc, unit="batch", leave=False):
            b = {k: v.to(device) for k, v in b.items() if k != "labels"}
            with torch.autocast(device, enabled=device == "cuda"):
                # sigmoid turns each logit into an independent probability
                out.append(torch.sigmoid(model(**b).logits).float().cpu().numpy())
        return np.concatenate(out)

    # ---- optimiser
    loader = DataLoader(idx["train"], batch_size=BATCH, shuffle=True, collate_fn=collate)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
    steps = EPOCHS * len(loader)
    # learning rate ramps up over the first 6% of steps, then falls linearly to 0
    sched = get_linear_schedule_with_warmup(opt, int(0.06 * steps), steps)
    # mixed precision on GPU: faster, and the scaler stops small gradients vanishing
    scaler = torch.amp.GradScaler(enabled=device == "cuda")
    # binary cross-entropy with the rare-component weights (replaces the model's
    # built-in loss, which weights every component equally)
    loss_fn = torch.nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor(pos_weight, dtype=torch.float32, device=device))

    # ---- training loop
    print(f"training on {len(idx['train'])} learnings "
          f"({len(loader)} batches x {EPOCHS} epochs), "
          f"val {len(idx['val'])}, reserve {len(idx['reserve'])}")
    best = (-1, None)  # (best val score, per-component thresholds that achieved it)
    for ep in range(EPOCHS):
        model.train()
        total = 0.0
        bar = tqdm(loader, desc=f"epoch {ep + 1}/{EPOCHS}", unit="batch")
        for i, b in enumerate(bar):
            b = {k: v.to(device) for k, v in b.items()}
            labels = b.pop("labels")
            with torch.autocast(device, enabled=device == "cuda"):
                logits = model(**b).logits
            loss = loss_fn(logits.float(), labels)  # in float32 for stability
            # standard update: clear grads, backprop, clip, step
            opt.zero_grad()
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)  # avoid huge updates
            scaler.step(opt)
            scaler.update()
            sched.step()
            total += loss.item()
            bar.set_postfix(loss=f"{loss.item():.4f}", avg=f"{total / (i + 1):.4f}",
                            lr=f"{sched.get_last_lr()[0]:.1e}")

        # ---- end of epoch: check on val
        Pv = predict(idx["val"], desc=f"epoch {ep + 1} validating")
        # tune one threshold per component on val, then score val with them
        thr, shared = tune_thresholds(Y[idx["val"]], Pv)
        mv = metrics(Y[idx["val"]], Pv, thr, ids, comps)
        score = mv[SELECT_BY]
        print(f"epoch {ep + 1}: train loss {total / len(loader):.4f}  "
              f"val micro-F1 {mv['micro_f1']:.4f}  macro-F1 {mv['macro_f1']:.4f}  "
              f"(thresholds {thr.min():.2f}-{thr.max():.2f}, shared {shared:.2f})")
        # keep only the best epoch's weights (and its thresholds) on disk
        if score > best[0]:
            print(f"  new best {SELECT_BY}, saving to {MODEL_OUT}")
            best = (score, thr)
            model.save_pretrained(MODEL_OUT)
            tok.save_pretrained(MODEL_OUT)
            json.dump({comps[i]["component_code"]: float(t) for i, t in zip(ids, thr)},
                      open(MODEL_OUT / "thresholds.json", "w"), indent=1)

    # ---- final: reload the best epoch, score the reserve once, tag everything
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_OUT).to(device)
    thr = best[1]
    all_rows = list(range(len(recs)))
    print(f"\nreloaded best epoch (val {SELECT_BY} {best[0]:.4f}), tagging all records")
    P = predict(all_rows, desc="tagging all")

    # reserve_metrics.json: run settings plus reserve scores
    m = {"model": BASE, "epochs": EPOCHS, "lr": LR, "max_len": MAX_LEN,
         "pos_weight_power": POS_WEIGHT_POWER, "pos_weight_max": POS_WEIGHT_MAX,
         "pos_weight": {comps[i]["component_code"]: round(float(w), 2)
                        for i, w in zip(ids, pos_weight)},
         "select_by": SELECT_BY, f"best_val_{SELECT_BY}": best[0],
         "sizes": {s: len(v) for s, v in idx.items()},
         "reserve": metrics(Y[idx["reserve"]], P[idx["reserve"]], thr, ids, comps)}
    json.dump(m, open(OUT / "reserve_metrics.json", "w"), indent=2)

    # per_tagged.jsonl: one line per record, validated tags vs HumBERT tags
    with open(OUT / "per_tagged.jsonl", "w", encoding="utf-8") as f:
        for n, r in enumerate(recs):
            # tags above their component's threshold, plus the top tag so none are left empty
            keep = set(np.where(P[n] >= thr)[0]) | {int(P[n].argmax())}
            f.write(json.dumps({
                "id": r["id"], "appeal_code": r["appeal_code"],
                "set": which.get(r["id"]), "text": r["_text"],
                "per_validated": [{"id": c, "code": comps[c]["component_code"],
                                   "title": comps[c]["title"]} for c in r[FIELD]],
                "per_humbert": [{"id": ids[k], "code": comps[ids[k]]["component_code"],
                                 "title": comps[ids[k]]["title"],
                                 "score": round(float(P[n, k]), 4)}
                                for k in sorted(keep, key=lambda k: -P[n, k])],  # highest first
            }, ensure_ascii=False) + "\n")

    # print the headline reserve numbers
    r = m["reserve"]
    print(f"\nRESERVE ({r['n']} learnings, thresholds {thr.min():.2f}-{thr.max():.2f})")
    for k in ("top1_accuracy", "exact_match", "micro_precision", "micro_recall",
              "micro_f1", "macro_f1"):
        print(f"  {k:16} {r[k]:.4f}")


if __name__ == "__main__":
    # `python tag_learnings.py split` or `python tag_learnings.py train` (default)
    {"split": split, "train": train}[sys.argv[1] if len(sys.argv) > 1 else "train"]()
