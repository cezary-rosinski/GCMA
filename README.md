# Grammar of Conspiracy Matrix Analysis (GCMA)

GCMA is a computational framework for modeling how conspiracy is linguistically constructed in early modern diplomatic correspondence (with a particular focus on Henry Wotton’s dispatches). Rather than treating conspiracy as a binary yes/no category, GCMA approaches it as a patterned interaction between lexis, syntax, discourse markers, and evidentiary posture.

The repository includes prompt-generation utilities, example GCMA outputs (JSON), and evaluation scripts that quantify procedural reliability across repeated LLM runs.

---

## Conceptual framework

GCMA distinguishes three evidentiary modes:

- **Observed conspiracies**  
  Reports of covert actions or secret negotiations grounded in datable documents, direct testimony, or cross-checked intelligence.

- **Rumored conspiracies**  
  Claims based on partial, secondhand, or hedged evidence, typically signaled by markers of hearsay (e.g., “as I hear,” “the speech runneth”).

- **Inferred conspiracies**  
  Interpretive extrapolations of hidden motives or designs based on circumstantial reasoning (e.g., “it appeareth,” “surely nothing but a device”).

GCMA also tracks a fourth dimension:

- **Paranoia**  
  Passages where suspicion intensifies beyond available evidence, marked by overgeneralization, absolutizing distrust, or hyperbolic rhetoric.

---

## Implementation (LLM-assisted close reading)

GCMA is implemented as a structured, prompt-driven LLM protocol. For each letter, the system:

1. Segments the text into analytically meaningful units.
2. Assigns evidentiary labels (observed / rumored / inferred; plus paranoia as a separate dimension).
3. Extracts **markers of conspiratorial language**, including:
   - modal verbs
   - evaluative lexis
   - conditional constructions
   - discourse markers of hearsay and inference
   - salient punctuation patterns
4. Identifies named actors implicated in conspiratorial claims.
5. Produces a fully structured JSON output plus brief natural-language rationales.

The design goal is **intrinsic interpretability**: historians can inspect and contest model decisions at the level of individual excerpts, stylistic features, and whole letters.

---

## Repository structure

(Directory names may vary depending on your local setup.)

```
GCMA/
├── GCMA_generation.py
├── GCMA_generation_validation.py
├── GCMA_validation.py
├── data/
│   ├── GCMA/           # generated prompt files (txt)
│   └── outputs/        # GCMA JSON outputs (per run)
├── evaluation_outputs/ # CSV evaluation tables
└── notebooks/          # optional notebooks (prompt gen / evaluation)
```

### Main scripts

- `GCMA_generation.py`  
  Generate standardized GCMA prompts from a metadata table (one row per letter).

- `GCMA_generation_validation.py`  
  Validate that prompt generation produces correctly formatted prompt files.

- `GCMA_validation.py`  
  Compute procedural stability metrics across repeated runs (distribution stability, core stability, agreement).

---

## Input data format

Prompt generation expects one record per letter with (at minimum) the following columns:

- `letter_ID`
- `document type`
- `Date`
- `Author`
- `Recipient`
- `keywords`
- `Abstract`
- `full text`

Notes:
- `keywords` may be a `|`-separated list and can embed authority links (e.g., `Label@URL$surface_form`).
- When exporting to CSV, ensure `full text` is properly quoted so line breaks remain inside a single cell.

---

## Validation protocol (procedural reliability)

Because GCMA relies on an LLM rather than a custom-trained supervised classifier, reliability is demonstrated procedurally.

In the pilot study, six letters were processed three times each under identical prompt conditions (18 total runs). Outputs were evaluated along four dimensions:

1. **Structural integrity**  
   - JSON schema validity  
   - exact match between excerpt counts and overview counts

2. **Distributional stability**  
   - stability of observed/rumored/inferred proportions across runs  
   - measured via Jensen–Shannon divergence

3. **Paranoia consistency**  
   - stability of paranoia detection under identical conditions

4. **Semantic core retention**  
   - stability of the “core” excerpts across runs  
   - excerpt matching via cosine similarity over character n-grams  
   - agreement on labels for matched passages

The results support strong structural reliability and high macro-level stability of evidentiary distributions, with most variability concentrated in segmentation granularity and salience selection rather than systematic classificatory drift.

---

## Usage

### 1) Generate prompts
Prepare a table (CSV / Google Sheet) with the columns listed above, then run:

```bash
python GCMA_generation.py
```

This will generate one prompt per letter (typically `.txt` files).

### 2) Run GCMA with an LLM
Copy/paste each prompt into your LLM interface (e.g., ChatGPT) and save the JSON outputs (one file per run).

### 3) Evaluate stability across runs
Place JSON outputs in the expected directory structure and run:

```bash
python GCMA_validation.py
```

The script produces CSV tables (e.g., distribution per run, JS divergence, core stability summary, detailed core matches).

---

## Scope

GCMA was developed for early modern diplomatic correspondence (late 16th–early 17th century), but the analytical grammar can be adapted to other corpora involving intelligence writing, political suspicion, or polemical rhetoric.

---

## License

Add an appropriate open-source license (e.g., MIT or Apache 2.0) if you intend to publish and reuse the code broadly.

---

## Maintainer

Cezary Rosiński  
Institute of Literary Research, Polish Academy of Sciences

For questions or collaboration proposals, please contact cezary.rosinski@ibl.waw.pl.
