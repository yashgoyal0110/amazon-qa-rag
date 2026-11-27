# Project Guide: the whole project (M1 to M6), from zero

This guide is for **you**. Read it top to bottom once and you'll be able to explain every part of the project, answer viva questions, and know where everything is.

**Contents**
1. The project in one minute
2. Key ideas explained simply
3. The handbook: what was asked
4. M1 explained
5. The data
6. M2: the notebook, step by step
7. Results and what they mean
8. Decisions we made, and why
9. Files and folders
10. How to run it
11. Gemini setup
12. Likely viva questions (with answers)
13. M3 to M6 explained (and more viva questions)
14. Glossary

---

## 1. The project in one minute

On Amazon, shoppers ask questions on product pages (*"Will this case fit my Galaxy S5?"*). Other customers answer them, sometimes days later, sometimes never, and sometimes wrongly.

We are building an **AI assistant that answers those questions instantly**. It works in two steps:

1. **Search** the product's description and customer reviews for the relevant sentences.
2. **Ask an LLM (Gemini 3.8 Flash)** to answer using *only* what was found, or to say "I'm not sure" if the answer isn't there.

This two-step method is called **RAG (Retrieval-Augmented Generation)**.

The "research" part of the project: there are several ways to do step 1 (the search). We will **compare four search strategies** and measure which one gives the most **accurate**, most **robust** and least **hallucinating** answers.

So far we have finished:
- **M1:** defined the problem, users, goals, how we'll measure success, and checked it's doable.
- **M2:** downloaded, cleaned, explored and split the data, and built the "knowledge base" the search will use.

No model has been built yet. That starts in M3.

---

## 2. Key ideas explained simply

| Term | Simple explanation | Example in our project |
|---|---|---|
| **NLP** | Natural Language Processing: making computers work with human language | Understanding a customer's question |
| **LLM** | Large Language Model: an AI that reads and writes text (like ChatGPT or Gemini) | Gemini 3.8 Flash writes the answers |
| **Hallucination** | When an LLM confidently states something false or made up | Saying "yes, it fits the S5" when nothing says so |
| **RAG** | Retrieval-Augmented Generation: first *look up* evidence, then let the LLM answer *from that evidence* | Find reviews mentioning "S5", then answer |
| **Retrieval / retriever** | The search step that finds relevant text | Picking the 5 most relevant reviews out of 100 |
| **Knowledge base (KB)** | The collection of documents the retriever searches | Product descriptions + customer reviews |
| **BM25** | Classic **keyword** search: scores documents by how many of the question's words they contain (rare words count more) | "Galaxy S5" matches reviews that literally say "Galaxy S5" |
| **Embeddings / semantic search** | Turn text into number-vectors so texts with similar **meaning** are close together | "battery life" matches "how long does it last" |
| **Hybrid search** | Combine BM25 and semantic search | Best of both |
| **Reference answer** | The "correct" answer we compare against | The community answer in the dataset |
| **Train / validation / test** | Three separate parts of the data: *train* to build or tune, *validation* to choose settings, *test* for the final score (used once) | 70% / 15% / 15% |
| **Data leakage** | When information from the test set sneaks into development, making scores look better than they really are | The same product in train and test |
| **ASIN** | Amazon's product ID | `1466736038` = a Samsung Galaxy S III |

---

## 3. The handbook: what was asked

The faculty handbook offers two tracks. We chose the **Industry Track** (build a real-world system and show business value).

| Milestone | Industry Track deliverables | Status |
|---|---|---|
| **M1** Problem Definition & Business Case | Problem brief, User identification, Business objective, Success metrics, Feasibility analysis | ✅ Done |
| **M2** Data Understanding & Preparation | Data card, Exploratory analysis, Data cleaning, Statistical analysis / Train-val-test split, Privacy considerations | ✅ Done |
| M3 Baseline & Model Development | Baseline model, Candidate approaches, Version-controlled code, Experiment log | Next |
| M4 Evaluation & Optimization | Optimisation, Inference, Improvement iterations, Robustness testing | |
| M5 Deployment Prototype | Working app/API, Deployment, Monitoring, Failure handling | |
| M6 Final Delivery | Technical report, GitHub repo, Live demo, Business presentation, Viva | |

Where each M1/M2 deliverable lives:

| Deliverable | File / section |
|---|---|
| Problem brief | `M1_Problem_Definition.md`, section 1 |
| User identification | `M1_Problem_Definition.md`, section 2 |
| Business objective | `M1_Problem_Definition.md`, section 3 |
| Success metrics | `M1_Problem_Definition.md`, section 4 |
| Feasibility analysis | `M1_Problem_Definition.md`, section 5 |
| Data card | `M2_Data_Preparation/Data_Card.md` |
| Exploratory analysis | Notebook sections 2 and 5; `M2_Report.md` section 2 |
| Data cleaning | Notebook section 3; `M2_Report.md` section 3 |
| Statistical analysis | Notebook section 5; `M2_Report.md` section 4 |
| Train / val / test split | Notebook section 6; `M2_Report.md` section 5 |
| Privacy considerations | Notebook section 4; `M2_Report.md` section 6 |

---

## 4. M1 explained

M1 is a **planning document**. No code. It answers: *what problem, for whom, why it matters, how we'll measure success, and can we actually do it?*

### 4.1 Problem brief
- Shoppers ask questions and **wait** for other customers to answer.
- Many questions go **unanswered**; some answers are **wrong**.
- The answer is often **already in the description or reviews**, but nobody reads hundreds of reviews.
- **Solution:** a RAG assistant that searches the product's own text and answers instantly, or says "not sure".

**The four strategies we will compare (in M3/M4):**

| Code | Strategy | Why include it |
|---|---|---|
| S0 | No retrieval (LLM alone) | Reference point: shows how much the LLM makes up without evidence |
| S1 | BM25 keyword search | Good for exact model names ("S4") |
| S2 | Semantic (embedding) search | Good for paraphrases |
| S3 | Hybrid (S1 + S2) | Might combine the strengths |

**Scope:** product questions only. Order questions (refunds, tracking) are out of scope because they need private customer data.

### 4.2 Users
- **Shopper (primary):** wants fast, correct answers.
- **Support agent:** gets a draft answer with evidence.
- **Seller/brand:** learns what the listing is missing.

### 4.3 Business objective
*Answer product questions instantly and reliably, without inventing facts.*
Benefits: more sales (no waiting), fewer returns (correct "will it fit?" answers), lower support cost, more trust.
**Key idea:** a wrong confident answer is *worse* than no answer, which is why hallucination is a main metric.

### 4.4 Success metrics (targets)

| Metric | What it means | Target |
|---|---|---|
| Evidence Recall@5 | Do the top 5 retrieved passages contain the answer's key words? | ≥ 70% |
| Yes/No accuracy | On questions with a clear Yes/No answer | ≥ 80% |
| Open-ended correctness | A judge model says the answer agrees with the reference | ≥ 60% |
| Hallucination rate | Answers containing claims not supported by the evidence | ≤ 10% |
| Robustness | Accuracy drop when questions have typos or are reworded | ≤ 5 points |
| Abstention | Says "not sure" when the answer isn't in the KB | ≥ 50% of those cases |
| Latency | 95% of answers return within | 5 seconds |
| Coverage | Share of questions answered confidently | ≥ 70% |

**Where the 80% comes from:** M2 found that answering "Yes" to every yes/no question would already be right **73%** of the time. A useful model must clearly beat that, so 80% is the target.

**Why two Gemini models?** Gemini **3.8 Flash** writes the answers, and Gemini **3.5 Flash** judges them. Using a different model as judge avoids a model grading its own work. We'll also check 100 judgments by hand.

### 4.5 Feasibility
- **Data:** public, about 30k clean questions (from M2).
- **Models:** both Gemini models tested with our API key and working.
- **Compute:** retrieval runs on a laptop; the LLM runs via the API.
- **Cost:** we evaluate each strategy on a fixed sample of 500 test questions, so API calls stay small.
- **Risks:** noisy crowd answers, unclear labels, old data, judge bias, API limits. Each has a mitigation in the doc.

---

## 5. The data

### 5.1 Where it comes from
The **Amazon Question/Answer dataset** and **Amazon product data** by **Julian McAuley's lab at UC San Diego**. These are well-known datasets used in many research papers. We use the **Cell Phones & Accessories** category.

### 5.2 The three files

| File | What one line looks like | Count | Our use |
|---|---|---|---|
| `qa_Cell_Phones_and_Accessories.json.gz` | question, answer, product ID, question type | 85,865 questions | Questions + reference answers |
| `meta_Cell_Phones_and_Accessories.json.gz` | product title, brand, price, description | ~350k products (we keep the 10,407 asked about) | Knowledge base |
| `reviews_Cell_Phones_and_Accessories_5.json.gz` | reviewer, rating, review text | 194,439 reviews | Knowledge base |

They are **linked by the product ID (ASIN)**.

**A real question record:**
```python
{'questionType': 'yes/no', 'asin': '1466736038', 'answerTime': 'Mar 8, 2014',
 'unixTime': 1394265600, 'question': 'Is there a SIM card in it?',
 'answerType': 'Y', 'answer': 'Yes. The Galaxy SIII accommodates a micro SIM card.'}
```
- `questionType`: `yes/no` or `open-ended`
- `answerType`: only for yes/no questions: `Y`, `N` or `?` (unclear). These were **guessed automatically** by the dataset authors, not by humans.

**A real review record:**
```json
{"reviewerID": "A30TL5EWN6DFXT", "asin": "120401325X", "reviewerName": "christina",
 "reviewText": "They look good and stick good! ...", "overall": 4.0, "summary": "Looks Good",
 "unixReviewTime": 1400630400}
```
(`reviewerID` and `reviewerName` are personal data, so we drop them.)

### 5.3 Why this category?
Its questions look like real customer-support questions: mostly **compatibility** ("does it fit / work with ...").

### 5.4 Why not the Twitter customer-support dataset?
We considered *Customer Support on Twitter* (Kaggle). Rejected because:
- Most brand replies are "please DM us your order number", so there is no factual content to retrieve.
- It's about orders and accounts (private data), not product facts.
- It's full of personal Twitter handles (privacy).
- It needs a Kaggle login to download.

---

## 6. M2: the notebook, step by step

File: `M2_Data_Preparation/M2_Data_Preparation.ipynb`. Click **Run All**; it takes about 1 minute.

### Section 0: Setup
Imports libraries and creates folders.
- **pandas:** tables (DataFrames)
- **numpy:** numbers
- **matplotlib:** charts
- **scikit-learn:** `GroupShuffleSplit` for the split, plus a list of English stop words
- **scipy:** the chi-square test

`SEED = 42` fixes randomness, so everyone gets the same split.

### Section 1: Download
Downloads the 3 files into `data/raw/`, skipping any already downloaded.

### Section 2: First look
```python
def read_python_lines(path, keep=lambda line: True):
    with gzip.open(path, "rt") as f:
        return [ast.literal_eval(line) for line in f if keep(line)]
```
- The QA and metadata files are **not strict JSON** (they use single quotes, i.e. Python dictionaries), so we read each line with `ast.literal_eval`.
- The metadata file is huge, so `keep=` only parses lines for products that were actually asked about (faster).
- Reviews are proper JSON, so `pd.read_json(..., dtype=False)`. `dtype=False` stops pandas from turning IDs like `0110400550` into the number `110400550`.

Then a **missing-values table**:
- `answerType` missing 43%: expected, because open-ended questions don't have it.
- `brand` missing 51%, `description` missing 10%.

### Section 3: Cleaning

**3a/3b/3c text cleaning:**
```python
def clean_text(text):
    text = html.unescape(text)          # "&amp;" -> "&", "&#39;" -> "'"
    text = HTML_TAG.sub(" ", text)      # remove <br>, <p> ...
    return re.sub(r"\s+", " ", text).strip()   # collapse multiple spaces/newlines
```

**Products:** clean title/brand/description, convert price to a number, keep products with a title or description.

**Reviews:** keep only rating, summary, text and time (drop reviewer name/ID); remove empty and duplicate reviews.

**Questions (with a cleaning log):**
| Step | Left | Removed |
|---|---|---|
| Raw | 85,865 | |
| Remove empty question/answer | 85,859 | 6 |
| Remove duplicates (same product + same question) | 79,468 | 6,391 |
| Remove non-answers | 78,721 | 747 |
| Keep RAG-ready products | **29,707** | 49,014 |

**Non-answers** are found with a regular expression:
```python
NON_ANSWER = re.compile(r"\b(?:i don'?t know|not sure|no idea|can'?t say|sorry)\b", re.IGNORECASE)
is_non_answer = (qa.answer.str.split().str.len() <= 8) & qa.answer.str.contains(NON_ANSWER)
```
Only **short** answers (8 words or fewer) are removed, so a long helpful answer that starts with "Sorry for the late reply..." is kept.

**3d: RAG-ready filter.** We keep a question only if its product has **both** a description/title **and** at least one review. Most products have no reviews in the 5-core file, so this is the biggest cut, but it guarantees the retriever has something to search.

### Section 4: Privacy
```python
PII_PATTERNS = {
    "[EMAIL]": re.compile(r"\b[\w.+-]+@[\w-]+\.[a-z]{2,}\b", re.IGNORECASE),
    "[PHONE]": re.compile(r"(?<!\d)(?:\+?1[\s.-])?\(?\d{3}\)?[\s.-]\d{3}[\s.-]\d{4}(?!\d)"),
}
```
- Finds emails and phone numbers inside any text and replaces them with `[EMAIL]` / `[PHONE]`.
- The phone pattern requires separators (`555-123-4567`, `(555) 123 4567`), so plain 10-digit product codes aren't masked by mistake.
- Found: **132 emails, 73 phone numbers**.

### Section 5: Exploratory and statistical analysis

**5.1 Question types** → chart `1_question_types.png`
- 58% yes/no, 42% open-ended.
- Yes/no answer labels: 45% Unclear, 40% Yes, 15% No.
- Of the 9,436 clear ones, 73% are Yes, so **"always Yes" = 73%**, the baseline to beat.

**5.1 Question words** → chart `2_question_words.png`
- First words: *does, will, is, can*.
- Top words (stop words removed): *does, work, phone, case, fit, iphone, galaxy*. Mostly compatibility.
- `content_words()` lowercases, splits into words, and drops stop words ("the", "and") and words shorter than 3 letters.

**5.2 Text lengths** → chart `3_text_lengths.png`

| | Median words | 95th percentile |
|---|---|---|
| Question | 11 | 28 |
| Answer | 18 | 77 |
| Review | 51 | 325 |
| Description | 96 | 296 |

Meaning: short questions, long documents. Long reviews will be chunked in M3.

**5.3 Per product** → chart `4_per_product.png`
- Questions per product: max 10 (the dataset authors capped it); 54% have exactly 10.
- Reviews per product: median 14, max 836. 176 products have 100+.

**5.4 Is the answer in the knowledge base?** → chart `5_answer_in_kb.png`
```python
def answer_overlap(row):
    words = set(content_words(row.answer))
    return len(words & kb_vocab[row.asin]) / len(words) if len(words) >= 3 else np.nan
```
- `kb_vocab[asin]` = all content words in that product's description + reviews.
- For each answer: what share of its content words appear in its product's KB?
- Answers with fewer than 3 content words (like "Yes") are skipped.
- Result: median 56%; **62%** have at least half; **10%** have less than a quarter.
- This is a **rough estimate** (word overlap, not meaning), but it tells us most answers are findable, and gives us a "probably not answerable" set for hallucination tests.

### Section 6: Train / validation / test split
```python
outer = GroupShuffleSplit(n_splits=1, test_size=0.30, random_state=SEED)
train_idx, temp_idx = next(outer.split(qa, groups=qa.asin))
inner = GroupShuffleSplit(n_splits=1, test_size=0.50, random_state=SEED)
val_idx, test_idx = next(inner.split(temp, groups=temp.asin))
```
- **GroupShuffleSplit** splits by **groups** (here, products), so all questions about one product end up in the same split.
- Two steps: 70% train / 30% rest, then the rest halved into 15% validation / 15% test.
- Note: `test_size` counts **products**, not rows, so the row shares come out as 70.2 / 15.1 / 14.7%.
- `assert` lines check that no product is in two splits. If one were, the notebook would stop with an error.
- **Chi-square test:** checks whether the mix of yes/no vs open-ended questions is the same in all three splits. χ² = 2.26, **p = 0.322**. Since p > 0.05, there is no significant difference, so the splits are balanced.

### Section 7: Knowledge base and saving
Each KB row is one **document**:
- **Product page:** `"Product: ...\nBrand: ...\nPrice: $...\nDescription: ..."`
- **Review:** `"<summary>. <review text>"` plus its star rating

**The community answers are never put in the KB.** They are what we grade against; putting them in would be cheating (label leakage).

Saved files:
| File | What |
|---|---|
| `data/processed/train.csv` | 20,859 questions |
| `data/processed/val.csv` | 4,490 questions |
| `data/processed/test.csv` | 4,358 questions |
| `data/processed/knowledge_base.parquet` | 108,788 documents (3,614 product pages + 105,174 reviews) |
| `data/processed/m2_summary.json` | Key numbers |

Columns in the CSVs: `qid, asin, product_title, question_type, answer_type, question, answer, answer_kb_overlap, answer_time`.

---

## 7. Results and what they mean

| Result | Number | Why it matters |
|---|---|---|
| Clean questions | 29,707 on 3,614 products | Enough for a solid evaluation |
| Knowledge base | 108,788 documents | What the retriever will search |
| "Always Yes" baseline | 73% | Any model must beat this |
| Unclear yes/no labels | 45% | Only score yes/no on the 9,436 clear ones |
| Answers mostly in KB | 62% | RAG has real evidence to use |
| Answers barely in KB | 10% | Hallucination / "not sure" test set |
| Split balance | p = 0.32 | Splits are comparable |
| Leakage | 0 shared products | Test scores will be honest |
| PII masked | 132 emails, 73 phones | Privacy handled |
| Data period | 2006–2015 (mostly 2013–14) | Old products, fine for comparing methods |
| Review ratings | 56% are 5-star | Positive bias: answers might lean "yes" |

---

## 8. Decisions we made, and why

| Decision | Why |
|---|---|
| Industry Track | Build a working system with business value |
| Amazon QA, Cell Phones category | Real customer questions with real answers, linked to product text; compatibility questions resemble support |
| Not the Twitter dataset | No factual evidence to retrieve; private order data; user handles |
| Keep only RAG-ready products | A retriever needs something to search |
| Remove short non-answers | "Not sure" isn't a valid reference answer |
| Split by product | Prevents near-duplicate questions leaking into test |
| Answers never in the KB | Would leak the labels |
| Score yes/no only on clear labels | 45% of labels are unclear |
| Gemini 3.8 Flash as answerer, 3.5 Flash as judge | Newest models we can access; separate judge avoids self-grading |
| Fixed 500-question evaluation sample | Keeps API cost and time small |
| One notebook, fixed seed | Anyone can reproduce identical results |

---

## 9. Files and folders

```
nlp/
├── Presentation.html                ← open in a browser to present
├── PROJECT_GUIDE.md                 ← this file
├── README.md                        ← short project overview
├── M1_Problem_Definition/
│   └── M1_Problem_Definition.md     ← M1 submission
├── M2_Data_Preparation/
│   ├── M2_Data_Preparation.ipynb    ← all M2 code (with outputs)
│   ├── M2_Report.md                 ← M2 written summary
│   ├── Data_Card.md                 ← dataset description
│   └── figures/                     ← 5 charts
├── data/                            ← created by the notebook (not in Git)
│   ├── raw/                         ← 3 downloaded files (~150 MB)
│   └── processed/                   ← train/val/test.csv, knowledge_base.parquet
├── requirements.txt                 ← Python libraries
├── .env                             ← your Gemini API key (secret!)
├── .gitignore                       ← stops .env, .venv and data/ going to Git
└── .venv/                           ← Python environment (already set up)
```

---

## 10. How to run it

```bash
cd ~/Desktop/nlp
source .venv/bin/activate                 # the environment is already created
jupyter notebook M2_Data_Preparation/M2_Data_Preparation.ipynb
# then in the browser: Kernel → Restart & Run All
```
On a fresh machine, first do `python3 -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt`.

**Presenting:** double-click `Presentation.html`.
- `←` / `→` change slides
- `N` shows speaker notes (what to say for each slide)
- `S` hides the sidebar
- `F` goes fullscreen

---

## 11. Gemini setup

- Your key is stored in `.env` as `GEMINI_API_KEY=...`. `.gitignore` keeps it out of Git.
- Tested and working: `gemini-3.8-flash` and `gemini-3.5-flash`.
- With plain REST calls, pass the key as `?key=...` in the URL (the header method returned errors in our test). In M3 we'll use Google's `google-genai` Python library, which handles this.
- ⚠️ The key was pasted in a chat, so create a new one in Google AI Studio before making the repo public.
- M1 and M2 don't call Gemini at all; it's first used in M3.

---

## 12. Likely viva questions (with answers)

**Q: What is RAG and why use it here?**
A: Retrieval-Augmented Generation: first search for relevant evidence, then have the LLM answer from it. Product answers are usually in the description or reviews, and grounding the LLM in them reduces made-up answers.

**Q: What exactly are you investigating?**
A: How the retrieval strategy (none, BM25 keyword, semantic embeddings, hybrid) affects accuracy, robustness and hallucination rate.

**Q: Where does your data come from?**
A: The McAuley Lab (UC San Diego) Amazon Q&A dataset plus product metadata and 5-core reviews, Cell Phones & Accessories category, linked by ASIN.

**Q: Why did you drop from 85k to 30k questions?**
A: Mainly the RAG-ready filter: we keep only products that have both a description and reviews, so the retriever always has evidence. Also about 6.4k duplicates and 747 non-answers.

**Q: Why split by product instead of randomly?**
A: Questions about the same product share evidence and are often near-duplicates. A random split would put similar questions in train and test (data leakage) and inflate scores.

**Q: How do you know the splits are fair?**
A: A chi-square test on question type vs split gives p = 0.32 (> 0.05), so there is no significant difference. The code also asserts that no product is in two splits.

**Q: What is the 73% baseline?**
A: Among yes/no questions with a clear label, 73% of answers are "Yes". A model that always says yes scores 73%, so a real model must beat it. Our target is 80%.

**Q: How will you measure hallucination?**
A: Gemini 3.5 Flash acts as a judge: it checks whether each claim in the answer is supported by the retrieved passages. We validate the judge by hand on 100 examples.

**Q: Why use a different model as judge?**
A: To avoid a model grading its own outputs (self-preference bias).

**Q: What privacy steps did you take?**
A: Dropped reviewer names and IDs; masked 132 emails and 73 phone numbers in text; only public, masked text goes to the API; the API key is kept out of Git.

**Q: What does "answer in KB" overlap measure?**
A: The share of an answer's meaningful words that appear in that product's description and reviews. It's a rough estimate of whether the evidence exists: 62% of answers have at least half their words present, and 10% have less than a quarter.

**Q: What are the dataset's limitations?**
A: Reference answers are crowd answers (can be wrong); 45% of yes/no labels are unclear; data is from 2015 or earlier; reviews skew positive (56% 5-star); only English/US; the 5-core filter favours popular products.

**Q: Why not just use the LLM alone?**
A: It may invent facts about specific products it doesn't know. That's strategy S0, which we'll measure as the "no retrieval" reference point.

**Q: Why are reference answers not in the knowledge base?**
A: They're the labels. If the retriever could find them, the system would just copy the answer, which is label leakage.

**Q: Why GroupShuffleSplit twice?**
A: The first call makes 70% / 30%, the second halves the 30% into validation and test, always keeping products together.

---

## 13. M3 to M6 explained (and more viva questions)

**Where to look:** [M3 notebook](M3_Model_Development/M3_Model_Development.ipynb) · [M4 notebook](M4_Evaluation_Optimization/M4_Evaluation_Optimization.ipynb) · [M5 deployment](M5_Deployment/M5_Deployment.md) · [Final report](M6_Final_Delivery/Final_Report.pdf) · [Slides](M6_Final_Delivery/Presentation.html) · [Speaker script](M6_Final_Delivery/Presentation_Script.md)

### 13.1 M3: what we built
- One Python package, **`ragqa/`**, does everything: load passages, retrieve (S0–S3), call Gemini, judge, compute metrics, log experiments.
- **Per-product search:** we only search the passages of the product the shopper is looking at.
- **S1 BM25** = keyword search (`rank-bm25`). **S2 semantic** = Gemini embeddings (`gemini-embedding-001`, computed by the API, cached on disk). **S3 hybrid** = Reciprocal Rank Fusion: score = 1/(60 + BM25 rank) + 1/(60 + semantic rank).
- Gemini 3.8 Flash returns **JSON**: answer, yes/no, not_sure, sources. Gemini 3.5 Flash **judges** each answer against the real customer answer.
- Every run is written to **`experiments/experiment_log.csv`** with its settings, metrics and Git commit.
- **M3 finding:** S0 (no retrieval) is often right but 78% of its answers contain made-up details; RAG with the first prompt is far too cautious ("not sure" on ~75%).

### 13.2 M4: how we improved and evaluated it
| Step | Change | Accuracy (dev) |
|---|---|---|
| 0 | first prompt, 5 passages | 34% |
| 1 | prompt v2 (use indirect review evidence) | 41% |
| 2 | 10 passages | 46% |
| 3 | 20 passages (rejected: +50% tokens for little gain) | 49% |
| 4 | **prompt v3**: may give general guidance, but must label it "The product information doesn't say, but..." | **83%** |
| 5 | "high" thinking (rejected: 20× tokens, p95 34 s, no gain) | 82.5% |

**Final test (500 unseen questions):** accuracy 74% (no retrieval) → **90%** (hybrid); answers with unsupported claims 74% → **12%** (only **1%** among evidence-based answers). BM25, semantic and hybrid are **statistically tied** (McNemar p ≈ 0.5); hybrid is chosen because it is the most **robust** (worst drop 1.3 points vs 5.3 for semantic on paraphrases). Honest abstention on unanswerable questions: **72%**. Weak spot: strict yes/no accuracy (60%; 77% when it commits) does not beat "Always Yes" (78% on this sample), largely because the automatic yes/no labels are noisy.

### 13.3 M5: the deployed app
- `uvicorn app.main:app` → http://localhost:8000 (app), `/monitor` (dashboard), `/docs` (API docs).
- Every answer has a **badge**: green = based on product info & reviews, orange = labelled general guidance, grey = not sure, red = model knowledge only (S0) or service issue.
- **Performance:** median 3.6 s, p95 5.8 s (5 s target narrowly missed), 52 answers/min with 4 users, 100% success.
- **Failure handling:** Gemini down → show the best evidence instead of an error; embeddings down → BM25; bad input → friendly 4xx error; rate limit 30 requests/min.

### 13.4 Live demo (2 minutes)
1. Start the app **before** the presentation: `source .venv/bin/activate && uvicorn app.main:app --port 8000`.
2. Open **http://localhost:8000/?asin=B002QKZLZ6&q=does%20this%20fit%20the%20voyager%20legend&compare=1**: S0 says "No" (red badge), S1–S3 say "Yes" citing a review (the real answer is "Yes! a perfect fit").
3. Click any product on the left, click one of its example questions, press **Ask**, then open "Evidence" to show the cited review.
4. Open **/monitor** to show the dashboard.

All test-set answers are cached, so the demo questions answer instantly even on slow Wi-Fi.

### 13.5 Viva questions for M3–M6
**Q: Why use a different model as the judge?** So no model grades its own answers (self-preference bias). We also checked the judge against objective yes/no labels: 86.7% agreement.

**Q: What is Reciprocal Rank Fusion and why use it?** It adds 1/(60 + rank) from each retriever. It only uses ranks, so BM25 scores and cosine similarities (different scales) can be combined without tuning weights.

**Q: Which retrieval strategy is best?** The three RAG strategies (88–91%) are statistically tied; the big differences are retrieval vs no retrieval, and the prompt. We chose hybrid for robustness.

**Q: Why did accuracy jump so much with prompt v3?** Most questions ask for facts that are not in the product data. v1/v2 said "not sure" (counted as wrong); v3 gives useful general guidance but labels it, so the user knows it is not confirmed.

**Q: Isn't v3 just allowing hallucination?** It allows general answers but forces a visible label. Evidence-based answers contain unsupported claims only 1% of the time, labelled ones 20%. For risky categories you can switch to the strict prompt (0% unsupported claims).

**Q: How did you test robustness?** The same 150 test questions rewritten with typos, in casual text-speak, and paraphrased by Gemini 3.5 Flash. Hybrid drops at most 1.3 points.

**Q: How do you know the improvements are real?** A paired McNemar test on the same 500 questions (S3 vs S0: p < 0.0001) and 95% bootstrap confidence intervals.

**Q: Why tune on validation and test only once?** If you tune on the test set you overfit to it, and the reported numbers become too optimistic.

**Q: What did you optimise?** Number of passages (k = 10, not 20), thinking level (low, not high: 20× fewer output tokens, much faster), response caching, and pre-computed embeddings (retrieval 1.7 s → 0.45 s).

**Q: What happens if Gemini is down?** Retries with back-off, then the app shows the most relevant evidence passages instead of an error. We tested this live with an invalid key.

**Q: Which targets did you miss, and why?** Strict yes/no accuracy (noisy automatic labels), evidence-based coverage (the information is not in the data), word-overlap recall (a coarse proxy), and narrowly: unsupported claims (12% vs 10%) and p95 latency (5.8 s vs 5 s).

**Q: How would you improve it?** Add product specifications to the knowledge base, collect human labels to calibrate the judge, add a re-ranker, stream answers, and A/B test with real shoppers.

---

## 14. Glossary

- **Ablation:** removing one component to see its effect (more of a Research Track term).
- **Chi-square test:** a statistical test of whether category proportions differ between groups.
- **Chunking:** splitting long documents into smaller passages before retrieval.
- **Content words:** meaningful words, after removing stop words.
- **Data card:** a short standard document describing a dataset (source, contents, limits, privacy).
- **5-core:** a review subset where every product and every reviewer has at least 5 reviews.
- **LLM-as-judge:** using an LLM to grade another model's outputs.
- **p-value:** roughly, how likely a difference this large would be by chance. Above 0.05 usually means "no significant difference".
- **Parquet:** a compressed table file format, smaller and faster than CSV.
- **PII:** Personally Identifiable Information (names, emails, phone numbers).
- **Recall@5:** the share of questions where the right evidence is in the top 5 results.
- **Regular expression (regex):** a pattern for finding text, like an email address.
- **Seed:** a fixed number that makes "random" operations repeatable.
- **Stop words:** very common words ("the", "is", "and") ignored in word counts.
