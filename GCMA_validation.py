import os
import re
import json
import math
from pathlib import Path
from collections import defaultdict, Counter

import pandas as pd
#%%
# =========================
# CONFIG
# =========================
DATA_DIR = Path("./data/GCMA")  # <- wrzuć tu wszystkie pliki JSON
FILE_REGEX = re.compile(r"^(letter_\d+)_gcma_(\d+)\.json$", re.IGNORECASE)

CLASSES = ["observed", "rumored", "inferred", "none"]  # uwzględniam "none" jeśli model je zwraca
SIM_THRESHOLD = 0.86          # próg podobieństwa dla dopasowania excerptów (0..1)
CORE_K = 5                    # ile "najważniejszych" excerptów brać jako core (per run)
REFERENCE_RUN = 1             # run referencyjny (np. 1)
#%%
# =========================
# UTIL: text normalization + similarity
# =========================
def norm_text(s: str) -> str:
    if s is None:
        return ""
    s = str(s)
    s = s.lower()
    s = re.sub(r"\s+", " ", s).strip()
    return s

def char_ngrams(s: str, n: int = 5) -> Counter:
    s = norm_text(s)
    s = s.replace(" ", "_")
    if len(s) < n:
        return Counter([s]) if s else Counter()
    return Counter(s[i:i+n] for i in range(len(s)-n+1))

def cosine_sim(c1: Counter, c2: Counter) -> float:
    if not c1 or not c2:
        return 0.0
    inter = set(c1.keys()) & set(c2.keys())
    num = sum(c1[k] * c2[k] for k in inter)
    den1 = math.sqrt(sum(v*v for v in c1.values()))
    den2 = math.sqrt(sum(v*v for v in c2.values()))
    if den1 == 0 or den2 == 0:
        return 0.0
    return num / (den1 * den2)

def excerpt_sim(a: str, b: str) -> float:
    # stabilne i szybkie: cosinus na 5-gramach znakowych
    return cosine_sim(char_ngrams(a, 5), char_ngrams(b, 5))

# =========================
# UTIL: distribution metrics
# =========================
def normalize_dist(counts: dict, classes=CLASSES):
    total = sum(counts.get(c, 0) for c in classes)
    if total == 0:
        return {c: 0.0 for c in classes}
    return {c: counts.get(c, 0) / total for c in classes}

def js_divergence(p: dict, q: dict, classes=CLASSES, eps=1e-12) -> float:
    # Jensen–Shannon divergence (log2), zwracam w [0,1] dla 4 klas w przybliżeniu
    def kl(a, b):
        s = 0.0
        for c in classes:
            ai = max(a.get(c, 0.0), eps)
            bi = max(b.get(c, 0.0), eps)
            s += ai * math.log2(ai / bi)
        return s

    m = {c: 0.5 * (p.get(c, 0.0) + q.get(c, 0.0)) for c in classes}
    return 0.5 * kl(p, m) + 0.5 * kl(q, m)
#%%
# =========================
# LOAD FILES
# =========================
def load_json(path: Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)

def extract_excerpts(doc: dict):
    excerpts = doc.get("excerpts", []) or []
    out = []
    for ex in excerpts:
        out.append({
            "excerpt": ex.get("excerpt", "") or "",
            "gcma_classification": (ex.get("gcma_classification") or "").strip().lower(),
            "paranoia_detected": ex.get("paranoia_detected", None),
            "segment": ex.get("segment", "") or ""
        })
    return out

def overview_counts(doc: dict):
    ov = (doc.get("analysis_overview") or {}).get("no_of_excerpts") or {}
    return {k.strip().lower(): int(v) for k, v in ov.items() if isinstance(v, (int, float, str)) and str(v).strip() != ""}

def sanity_checks(doc: dict):
    problems = []
    if "text_source" not in doc:
        problems.append("missing:text_source")
    if "metadata" not in doc:
        problems.append("missing:metadata")
    if "excerpts" not in doc:
        problems.append("missing:excerpts")

    ex = doc.get("excerpts", [])
    if not isinstance(ex, list):
        problems.append("excerpts:not_a_list")
        ex_len = None
    else:
        ex_len = len(ex)

    ov = overview_counts(doc)
    ov_total = sum(ov.get(c, 0) for c in CLASSES if c in ov)
    if ex_len is not None and ov_total != 0:
        diff = ov_total - ex_len
    else:
        diff = None

    return problems, ex_len, ov_total, diff

def parse_files(data_dir: Path):
    records = []
    for p in sorted(data_dir.glob("*.json")):
        m = FILE_REGEX.match(p.name)
        if not m:
            continue
        letter_id = m.group(1)
        run_id = int(m.group(2))
        doc = load_json(p)

        problems, ex_len, ov_total, diff = sanity_checks(doc)

        excerpts = extract_excerpts(doc)
        # excerpt-derived counts
        cls_counts = Counter()
        paranoia_true = 0
        paranoia_false = 0
        for ex in excerpts:
            c = ex["gcma_classification"]
            if c not in CLASSES:
                # jeśli model zwróci coś dziwnego, wrzucamy do "none"
                c = "none"
            cls_counts[c] += 1
            if ex["paranoia_detected"] is True:
                paranoia_true += 1
            elif ex["paranoia_detected"] is False:
                paranoia_false += 1

        records.append({
            "letter_id": letter_id,
            "run": run_id,
            "path": str(p),
            "problems": "|".join(problems) if problems else "",
            "n_excerpts": ex_len if ex_len is not None else 0,
            "overview_total": ov_total,
            "overview_minus_excerpts_total": diff if diff is not None else 0,
            **{f"count_{c}": int(cls_counts.get(c, 0)) for c in CLASSES},
            "paranoia_true": paranoia_true,
            "paranoia_false": paranoia_false
        })

    df_runs = pd.DataFrame(records).sort_values(["letter_id", "run"]).reset_index(drop=True)
    return df_runs

# =========================
# CORE: pick top-K "representative" excerpts
# =========================
def pick_core_excerpts(excerpts: list, k: int = CORE_K):
    """
    Heurystyka "core" bez gold standardu:
    - preferuj dłuższe excerpt-y (często bardziej informacyjne)
    - preferuj klasy != none
    - opcjonalnie: preferuj te z mocnym segment label (tu tylko długość)
    """
    scored = []
    for idx, ex in enumerate(excerpts):
        txt = ex.get("excerpt", "") or ""
        c = (ex.get("gcma_classification") or "").strip().lower()
        if c not in CLASSES:
            c = "none"
        base = len(norm_text(txt))
        bonus = 150 if c != "none" else 0
        score = base + bonus
        scored.append((score, idx))
    scored.sort(reverse=True)
    core_idx = [idx for _, idx in scored[:min(k, len(scored))]]
    return core_idx

def match_core(ref_excerpts, tgt_excerpts, ref_core_idx, threshold=SIM_THRESHOLD):
    """
    Dopasowuje excerpt-y rdzeniowe z run referencyjnego do run docelowego.
    Zwraca listę matchy + podsumowanie.
    """
    tgt_used = set()
    matches = []
    for ref_idx in ref_core_idx:
        ref_txt = ref_excerpts[ref_idx]["excerpt"]
        best = None
        best_j = None
        for j, t in enumerate(tgt_excerpts):
            if j in tgt_used:
                continue
            sim = excerpt_sim(ref_txt, t["excerpt"])
            if best is None or sim > best:
                best = sim
                best_j = j
        if best is not None and best >= threshold:
            tgt_used.add(best_j)
            matches.append((ref_idx, best_j, best))
        else:
            matches.append((ref_idx, None, best if best is not None else 0.0))
    return matches

# =========================
# EVALUATION PIPELINE
# =========================
def evaluate_letter(letter_id: str, file_map: dict):
    """
    file_map: {run_id: path}
    """
    docs = {r: load_json(Path(p)) for r, p in file_map.items()}
    runs = sorted(docs.keys())

    # Build excerpt tables per run
    excerpts_by_run = {}
    for r in runs:
        ex = extract_excerpts(docs[r])
        # normalize class
        for e in ex:
            c = (e.get("gcma_classification") or "").strip().lower()
            if c not in CLASSES:
                c = "none"
            e["gcma_classification"] = c
        excerpts_by_run[r] = ex

    # ---- Distribution stability ----
    dist_rows = []
    for r in runs:
        ex = excerpts_by_run[r]
        counts = Counter(e["gcma_classification"] for e in ex)
        props = normalize_dist(counts)
        dist_rows.append({
            "letter_id": letter_id,
            "run": r,
            "total_excerpts": len(ex),
            **{f"count_{c}": counts.get(c, 0) for c in CLASSES},
            **{f"prop_{c}": props.get(c, 0.0) for c in CLASSES},
            "paranoia_true": sum(1 for e in ex if e.get("paranoia_detected") is True),
            "paranoia_false": sum(1 for e in ex if e.get("paranoia_detected") is False),
        })
    df_dist = pd.DataFrame(dist_rows).sort_values("run")

    # Pairwise JS divergence across runs (class distribution)
    js_rows = []
    for i in range(len(runs)):
        for j in range(i+1, len(runs)):
            r1, r2 = runs[i], runs[j]
            c1 = {c: df_dist.loc[df_dist["run"] == r1, f"count_{c}"].iloc[0] for c in CLASSES}
            c2 = {c: df_dist.loc[df_dist["run"] == r2, f"count_{c}"].iloc[0] for c in CLASSES}
            p1 = normalize_dist(c1)
            p2 = normalize_dist(c2)
            js = js_divergence(p1, p2)
            js_rows.append({
                "letter_id": letter_id,
                "run_a": r1,
                "run_b": r2,
                "js_divergence": js
            })
    df_js = pd.DataFrame(js_rows)

    # ---- Core stability ----
    if REFERENCE_RUN not in runs:
        ref_run = runs[0]
    else:
        ref_run = REFERENCE_RUN

    ref_ex = excerpts_by_run[ref_run]
    ref_core_idx = pick_core_excerpts(ref_ex, CORE_K)

    core_rows = []
    match_rows = []
    for tgt_run in runs:
        if tgt_run == ref_run:
            continue
        tgt_ex = excerpts_by_run[tgt_run]
        matches = match_core(ref_ex, tgt_ex, ref_core_idx, SIM_THRESHOLD)

        # compute agreements on matched
        matched = [m for m in matches if m[1] is not None]
        class_agree = 0
        paranoia_agree = 0
        for ref_i, tgt_i, sim in matched:
            if ref_ex[ref_i]["gcma_classification"] == tgt_ex[tgt_i]["gcma_classification"]:
                class_agree += 1
            if ref_ex[ref_i].get("paranoia_detected") == tgt_ex[tgt_i].get("paranoia_detected"):
                paranoia_agree += 1

            match_rows.append({
                "letter_id": letter_id,
                "ref_run": ref_run,
                "tgt_run": tgt_run,
                "ref_excerpt_idx": ref_i,
                "tgt_excerpt_idx": tgt_i,
                "similarity": sim,
                "ref_class": ref_ex[ref_i]["gcma_classification"],
                "tgt_class": tgt_ex[tgt_i]["gcma_classification"],
                "ref_paranoia": ref_ex[ref_i].get("paranoia_detected"),
                "tgt_paranoia": tgt_ex[tgt_i].get("paranoia_detected"),
                "ref_segment": ref_ex[ref_i].get("segment", ""),
                "tgt_segment": tgt_ex[tgt_i].get("segment", ""),
                "ref_excerpt": ref_ex[ref_i].get("excerpt", ""),
                "tgt_excerpt": tgt_ex[tgt_i].get("excerpt", "")
            })

        denom = max(len(matched), 1)
        core_rows.append({
            "letter_id": letter_id,
            "ref_run": ref_run,
            "tgt_run": tgt_run,
            "core_k": len(ref_core_idx),
            "matched_core": len(matched),
            "match_rate": len(matched) / max(len(ref_core_idx), 1),
            "avg_similarity_matched": sum(m[2] for m in matched) / denom if matched else 0.0,
            "class_agreement_on_matched": class_agree / denom if matched else 0.0,
            "paranoia_agreement_on_matched": paranoia_agree / denom if matched else 0.0
        })

    df_core = pd.DataFrame(core_rows)
    df_matches = pd.DataFrame(match_rows)

    return df_dist, df_js, df_core, df_matches

def run_all(data_dir: Path):
    df_runs = parse_files(data_dir)

    # group paths by letter+run
    by_letter = defaultdict(dict)
    for _, r in df_runs.iterrows():
        by_letter[r["letter_id"]][int(r["run"])] = r["path"]

    all_dist = []
    all_js = []
    all_core = []
    all_matches = []

    for letter_id, fmap in by_letter.items():
        df_dist, df_js, df_core, df_matches = evaluate_letter(letter_id, fmap)
        all_dist.append(df_dist)
        all_js.append(df_js)
        all_core.append(df_core)
        all_matches.append(df_matches)

    df_dist_all = pd.concat(all_dist, ignore_index=True) if all_dist else pd.DataFrame()
    df_js_all = pd.concat(all_js, ignore_index=True) if all_js else pd.DataFrame()
    df_core_all = pd.concat(all_core, ignore_index=True) if all_core else pd.DataFrame()
    df_matches_all = pd.concat(all_matches, ignore_index=True) if all_matches else pd.DataFrame()

    return df_runs, df_dist_all, df_js_all, df_core_all, df_matches_all
#%%
# =========================
# RUN + EXPORT
# =========================
df_runs, df_dist_all, df_js_all, df_core_all, df_matches_all = run_all(DATA_DIR)

print("=== FILE/SCHEMA SANITY CHECKS (per run) ===")
print(df_runs[[
    "letter_id","run","n_excerpts","overview_total","overview_minus_excerpts_total","problems"
]].to_string(index=False))

print("\n=== DISTRIBUTION (per letter & run) ===")
print(df_dist_all.head(20).to_string(index=False))

print("\n=== JS DIVERGENCE (distribution stability) ===")
print(df_js_all.to_string(index=False))

print("\n=== CORE STABILITY SUMMARY ===")
print(df_core_all.to_string(index=False))

# Save outputs
OUT = Path("./GCMA_evaluation_outputs")
OUT.mkdir(parents=True, exist_ok=True)

df_runs.to_csv(OUT/"sanity_checks_per_run.csv", index=False)
df_dist_all.to_csv(OUT/"distribution_per_letter_run.csv", index=False)
df_js_all.to_csv(OUT/"js_divergence_per_letter.csv", index=False)
df_core_all.to_csv(OUT/"core_stability_summary.csv", index=False)
df_matches_all.to_csv(OUT/"core_matches_detailed.csv", index=False)

print(f"\nSaved CSV outputs to: {OUT.resolve()}")