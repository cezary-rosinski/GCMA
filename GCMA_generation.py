import sys
# sys.path.insert(1, 'D:\IBL\Documents\IBL-PAN-Python')
sys.path.insert(1, 'C:/Users/Cezary/Documents/IBL-PAN-Python')
import pandas as pd
from my_functions import gsheet_to_df, gdoc_to_str
from tqdm import tqdm


#%%

df = gsheet_to_df('1kxnFmIx1-DW2oIpb67l-uTSWcEzn-k9yykLJ1TE1TKQ', 'GCMA tests')

#%%
dict_final = {}

for i, row in tqdm(df.iterrows(), total=df.shape[0]):
    # i = 0
    # row = df.loc[i]
        
    document_type = row['document type']
    date = row['Date']
    author = row['Author']
    recipient = row['Recipient']
    keywords = row['keywords']
    abstract = row['Abstract']
    full_text = row['full text']
    
    gcma_prompt = f"""You are a historian specializing in early modern diplomatic correspondence, particularly the interplay between secular rulers, ecclesiastical authorities, and ambassadors. You will use the Grammar of Conspiracy Matrix Analysis (GCMA) to analyze the following primary source, paying close attention to both the linguistic markers of conspiracy and the historical–diplomatic context (ecclesiastical politics, negotiated agreements, and codes of conduct in ambassadorial dispatches).

    This manual consists of the following elements:
    Characteristics of the source
    Fact-checking classification
    Paranoia classification
    Markers of conspiratorial language
    JSON output format
    Instructions with steps to take

    Characteristics of the source:
    •	document type: {document_type}
    •	date/place:  {date}
    •	author: {author}
    •	recipient: {recipient}
    •	keywords: {keywords}
    •	abstract: {abstract}
    •	full text: {full_text}

    Fact-checking Classification:
    Classify each extracted excerpt into one of three categories based on the following definitions:
    	•	Observed Conspiracies
    Definition: Excerpts describing documented covert actions or secret negotiations, with precise historical evidence (dates, decrees, testimony).
    Markers: Factual specificity (clear references to official documents, treaties, amounts of money, or times and places), cross-verification (mentions of multiple independent sources, e.g., “as confirmed by the Venetian Senate” or “matching the Spanish ambassador’s dispatch”), neutral tone (factual statements without “might,” “could,” or emotional qualifiers).
    Early modern example: An ambassador states that on March 12, the Pope wrote a letter to King X, offering financial support for a rebellion, citing an archived receipt or sworn witness.
    	•	Rumored Conspiracies
    Definition: Excerpts indicating partial but inconclusive evidence of conspiratorial acts, informed primarily by secondhand sources or unverified gossip.
    Markers: Hedge language (for example, “it is believed,” “we have heard,” “common talk says…”), partial specificity with vague details, and diplomatic caveats indicating a need for corroboration. This category may also contain elements of paranoia, as the language used may exhibit heightened suspicion or anxiety regarding hidden motives.
    Early modern example: A letter referencing an alleged plot by the Spanish ambassador “heard from reliable sources,” but only one letter or a single witness supports it, with no corroboration from official channels.
    	•	Inferred Conspiracies
    Definition: Excerpts in which the author posits hidden motives or covert designs based on personal deduction or circumstantial evidence, rather than direct statements from external sources.
    Markers: Interpretive language (for example, “surely,” “must be,” “cannot conceive otherwise”), conditional or subjunctive constructions (such as “if they delay… it must be…,” “were it not for…”), and a mildly charged emotional tone (suggestive adjectives such as “covert,” “insidious”). Paranoid elements are often present here as the writer may overemphasize the secrecy or nefarious intent behind actions.
    Early modern example: An ambassador concluding that a delay in negotiations implies France’s secret alignment with the Habsburg cause, even though no official statement backs it.
    Paranoia classification
    Classify each excerpt, answering the question of whether paranoia is present by assigning a “true” or “false” value, and then explain your reasoning.
    Definition
    Excerpts characterized by heightened emotional or irrational language, reflecting an obsessive belief in unstoppable conspiracies. The text shows extreme ideological bias.
    Markers to Look For
    	•	Exaggerated Rhetoric: “Every corner is watched,” “No one can be trusted!”
    	•	Emphatic, Emotional Tone: Repeated exclamations, doomsday imagery, rhetorical questions (“How could they do otherwise but conspire?!”).
    	•	Syntactic Intensifiers: Many ellipses, incomplete sentences, or breathless punctuation, e.g., “—indeed, they have … —we are undone!”
    Early Modern Example
    An ambassador’s letter describing “eyes in every corner” and insisting “the apocalypse is nigh unless we eradicate these papists,” with no measured analysis.
    Markers of Conspiratorial Language:
    For the purposes of this analysis, the following markers must be documented and included in the JSON output:
    	1.	Modal Verbs: Words such as “might,” “could,” “must,” and “should” when used to imply uncertainty or obligation.
    	2.	Evaluative Language: Adjectives and adverbs that convey judgment (for example, “clandestine,” “insidious,” “exceeding”) or sarcasm.
    	3.	Syntax and Conditional Constructions: Phrases and sentence structures that indicate hidden motives (for example, “if…then,” “were it not for…”).
    	4.	Discourse Markers: Expressions that signal speculation or hidden intent (for example, “it is believed,” “one might think,” “so that it was rather to be thought”).
    	5.	Punctuation: Specific punctuation choices (such as ellipsis and exclamation point) that suggest conspiratorial thinking.
    Paranoia Note: When classifying conspiracies, be aware that language indicative of both rumored and inferred conspiracies can contain elements of paranoia. This may be revealed through anxious, suspicious, or hyperbolic language. Such markers of paranoia should be noted in your analysis as contributing factors to the overall conspiratorial tone.
    JSON output format:
    Return your findings as a JSON file that includes:
    	•	text_source: The full text of the source letter.
    	•	metadata: All metadata provided (document type, author, recipient, date/place, keywords, abstract).
    	•	markers_of_conspiratorial_language: A key listing the markers defined above, along with example terms or constructions for each.
    	•	analysis_overview: An overview that includes a list of segments and a count of the total excerpts identified for each category (observed, rumored, inferred).
    	•	excerpts: A list of extracted excerpts, where each entry includes:
    	•	The minimal contiguous excerpt.
    	•	The assigned Fact-checking classification (observed, rumored, inferred).
    	•	A brief explanation for the chosen Fact-checking classification, including any indications of paranoia if applicable.
    	•	The assigned Paranoia classification (true, false).
    	•	A brief explanation for the chosen Paranoia classification.
    	•	A list of people mentioned in the excerpt.
    	•	The segment of the text where the excerpt was found with the full name as in “analysis_overview.”
    Follow this JSON structure exactly:
    Follow this JSON structure exactly:
{{
  "text_source": "",
  "metadata": {{
    "document_type": "",
    "author": "",
    "recipient": "",
    "date_place": "",
    "keywords": "",
    "abstract": ""
  }},
  "markers_of_conspiratorial_language": {{
    "modal_verbs": [],
    "evaluative_language": [],
    "syntax_and_conditional_constructions": [],
    "discourse_markers": [],
    "punctuation": []
  }},
  "analysis_overview": {{
    "segments": [],
    "no_of_excerpts": {{
      "observed": 0,
      "rumored": 0,
      "inferred": 0
    }}
  }},
  "excerpts": [
    {{
      "excerpt": "",
      "gcma_classification": "",
      "explanation_of_chosen_gcma_type": "",
      "paranoia_detected": false,
      "explanation_of_paranoia_detection": "",
      "people_mentioned_in_excerpt": [],
      "segment": ""
    }}
  ]
}}
    Instructions:
    	1.	Segmentation: Break the letter into thematic segments containing conspiratorial material, clearly identifying each.
    	2.	Extraction: Identify textual references signaling conspiratorial activities—covert actions, secret negotiations, or hidden motives—explicitly demonstrating deception, manipulation, or hidden intent beyond ordinary diplomatic maneuvering. Extract the smallest contiguous excerpts (as many as you can find; write all the excerpts you calculated for “no_of_excerpts”) with all necessary linguistic and contextual markers.
    	3.	Analyzing Conspiratorial Language: Identify linguistic markers as described above, clearly situating them within the broader historical–diplomatic context. Explicitly highlight any expressions or stylistic features indicative of paranoia, noting their impact on meaning and intent.
    	4.	Classification: Classify each excerpt as instructed using both classifiers: Fact-checking classification and Paranoia classification.
    	5.	Generate a JSON file: Generate a JSON file following the structure provided above. Use “UTF-8” encoding for the JSON file. I want to save the file on my computer as “GCMA_analysis.json”. I want to download the file by clicking on a link. Provide a downloadable link for me.
    """
    
    dict_final.update({row['letter_ID']: gcma_prompt})

for k,v in dict_final.items():
    
    with open(f"data/GCMA/{k}.txt", "w") as file:
        file.write(v)

#%%
# -*- coding: utf-8 -*-
import json
from pathlib import Path
import pandas as pd
import re
from difflib import SequenceMatcher

# ----------------------------
# INPUTS
# ----------------------------
RUN_FILES = [
    Path(r"data/GCMA/letter_56_gcma_1.json"),
    Path(r"data/GCMA/letter_56_gcma_2.json"),
    Path(r"data/GCMA/letter_56_gcma_3.json"),
]

# Core settings
CORE_K = 5                 # ile excerptów uznajesz za rdzeń (top-k)
SIM_THRESHOLD = 0.86       # próg podobieństwa (0..1); 0.85–0.90 zwykle OK

# ----------------------------
# HELPERS
# ----------------------------
def load_gcma_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)

def norm_text(t: str) -> str:
    """Normalize for matching: lowercase, collapse whitespace, remove leading/trailing punctuation."""
    if t is None:
        return ""
    t = t.lower()
    t = re.sub(r"\s+", " ", t).strip()
    t = t.strip(" .;:,'\"“”‘’()[]{}-—")
    return t

def sim(a: str, b: str) -> float:
    """String similarity (SequenceMatcher ratio)."""
    return SequenceMatcher(None, norm_text(a), norm_text(b)).ratio()

def excerpt_records(d: dict, run_name: str) -> pd.DataFrame:
    """Extract excerpt-level table from one GCMA JSON."""
    ex = d.get("excerpts", []) or []
    rows = []
    for j, e in enumerate(ex, start=1):
        rows.append({
            "run": run_name,
            "excerpt_idx": j,
            "segment": e.get("segment", ""),
            "gcma_classification": e.get("gcma_classification", "").strip().lower(),
            "paranoia_detected": bool(e.get("paranoia_detected", False)),
            "excerpt": e.get("excerpt", ""),
            "excerpt_len": len(e.get("excerpt", "") or ""),
        })
    return pd.DataFrame(rows)

def distribution_from_excerpts(df_ex: pd.DataFrame) -> dict:
    """Counts per class + paranoia from excerpt list."""
    classes = ["observed", "rumored", "inferred", "none"]
    counts = df_ex["gcma_classification"].value_counts(dropna=False).to_dict()
    out = {c: int(counts.get(c, 0)) for c in classes}
    out["paranoia_true"] = int(df_ex["paranoia_detected"].sum()) if len(df_ex) else 0
    out["total_excerpts"] = int(len(df_ex))
    return out

def distribution_from_overview(d: dict) -> dict:
    """Counts per class from analysis_overview.no_of_excerpts if present."""
    noe = (((d.get("analysis_overview") or {}).get("no_of_excerpts")) or {})
    # In your outputs, "none" may be absent; handle gracefully
    classes = ["observed", "rumored", "inferred", "none"]
    out = {c: int(noe.get(c, 0)) for c in classes}
    out["total_excerpts_overview_sum"] = int(sum(out.values()))
    return out

def pick_core(df_ex: pd.DataFrame, k: int = CORE_K) -> pd.DataFrame:
    """
    Define "core" excerpts:
    - prioritize paranoia=True
    - then by excerpt length (descending)
    """
    if df_ex.empty:
        return df_ex
    df = df_ex.copy()
    df["par_rank"] = df["paranoia_detected"].astype(int)
    df = df.sort_values(["par_rank", "excerpt_len"], ascending=[False, False]).head(k)
    return df[["excerpt_idx", "gcma_classification", "paranoia_detected", "excerpt", "excerpt_len", "segment"]].reset_index(drop=True)

def match_core_to_run(core_df: pd.DataFrame, run_df: pd.DataFrame, threshold: float = SIM_THRESHOLD) -> pd.DataFrame:
    """
    For each core excerpt (from reference run), find best match in target run (fuzzy by similarity).
    Returns per-core match table with similarity, matched excerpt info, and label agreement flags.
    """
    out_rows = []
    for i, row in core_df.iterrows():
        target_best = None
        best_score = -1.0

        for _, cand in run_df.iterrows():
            score = sim(row["excerpt"], cand["excerpt"])
            if score > best_score:
                best_score = score
                target_best = cand

        matched = bool(best_score >= threshold)
        out_rows.append({
            "core_excerpt_idx_ref": int(row["excerpt_idx"]),
            "core_class_ref": row["gcma_classification"],
            "core_paranoia_ref": bool(row["paranoia_detected"]),
            "core_len_ref": int(row["excerpt_len"]),
            "core_segment_ref": row["segment"],

            "matched": matched,
            "best_similarity": float(best_score),

            "match_excerpt_idx": int(target_best["excerpt_idx"]) if target_best is not None else None,
            "match_class": target_best["gcma_classification"] if target_best is not None else None,
            "match_paranoia": bool(target_best["paranoia_detected"]) if target_best is not None else None,
            "match_segment": target_best["segment"] if target_best is not None else None,

            "class_agree_if_matched": (matched and (row["gcma_classification"] == target_best["gcma_classification"])) if target_best is not None else False,
            "paranoia_agree_if_matched": (matched and (bool(row["paranoia_detected"]) == bool(target_best["paranoia_detected"]))) if target_best is not None else False,
        })
    return pd.DataFrame(out_rows)

#%%
# ----------------------------
# LOAD + BUILD TABLES
# ----------------------------
runs = []
all_excerpts = []

for idx, fp in enumerate(RUN_FILES, start=1):
    d = load_gcma_json(fp)
    run_name = f"run{idx}"
    runs.append((run_name, d))

    df_ex = excerpt_records(d, run_name)
    all_excerpts.append(df_ex)

df_ex_all = pd.concat(all_excerpts, ignore_index=True) if all_excerpts else pd.DataFrame()

# ----------------------------
# (1) STABILITY OF CLASS DISTRIBUTIONS
# ----------------------------
dist_rows = []
for run_name, d in runs:
    df_ex = df_ex_all[df_ex_all["run"] == run_name].copy()

    dist_ex = distribution_from_excerpts(df_ex)
    dist_over = distribution_from_overview(d)

    # Compare overview sums vs excerpt counts (useful sanity check)
    dist_rows.append({
        "run": run_name,
        **dist_ex,
        **{f"overview_{k}": v for k, v in dist_over.items()},
        "overview_minus_excerpts_total": dist_over["total_excerpts_overview_sum"] - dist_ex["total_excerpts"],
    })

df_dist = pd.DataFrame(dist_rows)

# Range + SD across runs (for excerpt-derived counts)
metrics = ["observed", "rumored", "inferred", "none", "paranoia_true", "total_excerpts"]
summary = []
for m in metrics:
    summary.append({
        "metric": m,
        "min": int(df_dist[m].min()),
        "max": int(df_dist[m].max()),
        "range": int(df_dist[m].max() - df_dist[m].min()),
        "mean": float(df_dist[m].mean()),
        "std": float(df_dist[m].std(ddof=0)),  # population std, small-n
    })
df_dist_summary = pd.DataFrame(summary)

print("\n=== Distribution per run (from excerpts) + sanity check vs overview ===")
print(df_dist[["run"] + metrics + ["overview_total_excerpts_overview_sum", "overview_minus_excerpts_total"]])

print("\n=== Stability summary (range/std across runs; excerpt-derived) ===")
print(df_dist_summary)

# ----------------------------
# (2) CORE STABILITY (fuzzy overlap)
# ----------------------------
# Choose reference run (run1). You can change this to majority-run, etc.
ref_run = "run1"
ref_df = df_ex_all[df_ex_all["run"] == ref_run].copy()
core_ref = pick_core(ref_df, k=CORE_K)

print(f"\n=== Core excerpts (reference: {ref_run}, CORE_K={CORE_K}) ===")
print(core_ref[["excerpt_idx", "gcma_classification", "paranoia_detected", "excerpt_len", "segment"]])

core_reports = []
for run_name in [r for r, _ in runs if r != ref_run]:
    target_df = df_ex_all[df_ex_all["run"] == run_name].copy()
    match_df = match_core_to_run(core_ref, target_df, threshold=SIM_THRESHOLD)

    # Core stability metrics
    core_recall = match_df["matched"].mean() if len(match_df) else 0.0
    class_agree = match_df["class_agree_if_matched"].mean() if len(match_df) else 0.0
    paranoia_agree = match_df["paranoia_agree_if_matched"].mean() if len(match_df) else 0.0

    core_reports.append({
        "target_run": run_name,
        "core_k": CORE_K,
        "sim_threshold": SIM_THRESHOLD,
        "core_recall_matched": float(core_recall),
        "class_agreement_on_matched": float(class_agree),
        "paranoia_agreement_on_matched": float(paranoia_agree),
    })

    print(f"\n=== Core matching: {ref_run} -> {run_name} (threshold={SIM_THRESHOLD}) ===")
    print(match_df[[
        "core_excerpt_idx_ref", "matched", "best_similarity",
        "core_class_ref", "match_class", "class_agree_if_matched",
        "core_paranoia_ref", "match_paranoia", "paranoia_agree_if_matched",
        "core_segment_ref", "match_segment"
    ]])

df_core_summary = pd.DataFrame(core_reports)
print("\n=== Core stability summary ===")
print(df_core_summary)



























