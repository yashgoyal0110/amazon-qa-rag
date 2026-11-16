# M2: Data Understanding & Preparation

**Project:** Answering Amazon customer questions with RAG (Industry Track)
**Code:** [M2_Data_Preparation.ipynb](M2_Data_Preparation.ipynb) (Run All, about 1 minute) · **Data card:** [Data_Card.md](Data_Card.md)

| Handbook deliverable | Where |
|---|---|
| Data card | [Data_Card.md](Data_Card.md) |
| Exploratory analysis | Section 2 below · notebook §2 and §5 |
| Data cleaning | Section 3 · notebook §3 |
| Statistical analysis | Section 4 · notebook §5 |
| Train / validation / test split | Section 5 · notebook §6 |
| Privacy considerations | Section 6 · notebook §4 |

---

## 1. Data used

Three public files from the McAuley Lab (UC San Diego) Amazon datasets, **Cell Phones & Accessories** category:

| File | Raw size | Role |
|---|---|---|
| Questions & answers | 85,865 questions / 10,407 products | Questions to answer + reference answers |
| Product metadata | 10,407 products asked about | Knowledge base: product pages |
| Reviews (5-core) | 194,439 reviews | Knowledge base: customer experience |

## 2. Exploratory analysis: what we found

![Question types](figures/1_question_types.png)

- **58% of questions are yes/no**, 42% open-ended.
- Among yes/no answers, the dataset's automatic label is **Unclear for 45%**. Of the clear ones, **73% are "Yes"**. So a model that always says "Yes" already scores 73%, and this is the baseline to beat in M3.

![Question words](figures/2_question_words.png)

- Questions start with **does / will / is / can**, and the top words are **work, phone, case, fit, iphone, galaxy**. Customers mainly ask about **compatibility**.
- Many questions contain **exact model names** ("S4", "iPhone 4"). Keyword search (BM25) should do well on these, while paraphrased questions need semantic search. This directly motivates comparing the retrieval strategies in M3.

![Per product](figures/4_per_product.png)

- **Questions per product** are capped at 10 in the source (54% of products have exactly 10).
- **Reviews per product** have a long tail: median 14, but 176 products have 100+ (max 836). For these, retrieval has to find the right few reviews among hundreds.

## 3. Data cleaning

**Text cleaning** for every field: decode HTML entities (`&amp;` → `&`), strip HTML tags, normalise whitespace.

**Cleaning funnel (questions):**

| Step | Questions left | Removed | Why |
|---|---|---|---|
| 1. Raw data | 85,865 | 0 | |
| 2. Remove empty question/answer | 85,859 | 6 | Nothing to learn from |
| 3. Remove duplicates (same product + question) | 79,468 | 6,391 | Avoid counting the same question twice |
| 4. Remove non-answers (*"Sorry, not sure"*) | 78,721 | 747 | Not real reference answers |
| 5. Keep products with description **and** reviews | **29,707** | 49,014 | RAG needs evidence to retrieve |

Step 5 is the main scoping decision. Most questions are about products that have no reviews in the 5-core file. Without reviews, retrieval strategies would have almost nothing to compare on, so we keep the 3,614 products that have both.

Reviews: 194,439 → 194,326 after removing empty (99) and duplicate (14) reviews → **105,174** after keeping only RAG-ready products.

## 4. Statistical analysis

**Text lengths (words)**

| | Count | Mean | Median | 95th pct | Max |
|---|---|---|---|---|---|
| Question | 29,707 | 13.2 | 11 | 28 | 59 |
| Answer | 29,707 | 26.5 | 18 | 77 | 831 |
| Review | 105,174 | 96.7 | 51 | 325 | 5,263 |
| Product description | 3,168 | 129.0 | 96 | 296 | 1,830 |

![Text lengths](figures/3_text_lengths.png)

**Takeaway:** short questions (one sentence) have to be matched against long, varied documents. Very long reviews (up to 5,000+ words) will need to be split into chunks in M3.

**Is the answer in the knowledge base?** For each answer with at least 3 content words (24,489 answers), we measured what share of its words appear in that product's description + reviews:

![Answer in KB](figures/5_answer_in_kb.png)

- Median overlap: **56%**
- **62%** of answers have at least half of their words in the knowledge base, so the evidence is likely retrievable.
- **10%** have less than a quarter, so these answers probably rely on outside knowledge. That makes them good test cases for **hallucination and "I don't know"** behaviour.

*(Word overlap is a rough proxy, but it gives an early estimate of how far RAG can go.)*

## 5. Train / validation / test split

| Split | Questions | Products | Share | Yes/no share |
|---|---|---|---|---|
| Train | 20,859 | 2,529 | 70.2% | 57.7% |
| Validation | 4,490 | 542 | 15.1% | 58.3% |
| Test | 4,358 | 543 | 14.7% | 58.9% |

- **Split by product, not by row** (`GroupShuffleSplit`, seed 42). Questions about the same product share the same evidence and are often near-duplicates. A random row split would leak them between train and test. A leakage check in the notebook confirms that no product appears in two splits.
- **Balanced:** a chi-square test of question type vs split gives χ² = 2.26, p = 0.322, so there is no significant difference between the splits.
- **The knowledge base never contains the reference answers.** Including them would be label leakage.

## 6. Privacy considerations

| Risk | Action | Found |
|---|---|---|
| Reviewer names & IDs | Columns dropped | 194k reviews |
| Emails inside text | Masked as `[EMAIL]` | 132 (92 answers, 35 reviews, 5 descriptions) |
| Phone numbers inside text | Masked as `[PHONE]` | 73 (44 answers, 19 reviews, 10 descriptions) |
| Sending data to the Gemini API (M3 onwards) | Only public, masked text is sent | n/a |
| API key | Stored in `.env`, listed in `.gitignore` | n/a |

## 7. Output: ready for M3

| File | Contents |
|---|---|
| `data/processed/train.csv`, `val.csv`, `test.csv` | 29,707 clean questions + reference answers |
| `data/processed/knowledge_base.parquet` | 108,788 documents (3,614 product pages + 105,174 reviews) |
| `data/processed/m2_summary.json` | Key numbers |

**Next (M3):** build the baseline: (S0) Gemini 3.8 Flash with no retrieval and (S1) BM25 retrieval + Gemini. Then compare them against semantic and hybrid retrieval.
