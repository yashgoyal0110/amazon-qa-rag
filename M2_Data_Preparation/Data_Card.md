# Data Card: Amazon Cell Phones & Accessories QA (RAG-ready)

A short "nutrition label" for the dataset used in this project. All numbers come from [M2_Data_Preparation.ipynb](M2_Data_Preparation.ipynb).

## At a glance

| | |
|---|---|
| **Task** | Answer customer product questions using retrieved product information |
| **Language** | English |
| **Domain** | Amazon.com, Cell Phones & Accessories category |
| **Time span** | Answers 2006–2015 (mostly 2013–2014); reviews 2001–2014 |
| **Questions (clean)** | **29,707** on **3,614** products |
| **Knowledge base** | **108,788** documents = 3,614 product pages + 105,174 reviews |
| **Splits** | Train 20,859 / Val 4,490 / Test 4,358 (split **by product**, seed 42) |

## Source

| File | Publisher | What we use it for |
|---|---|---|
| `qa_Cell_Phones_and_Accessories.json.gz` | McAuley Lab, UC San Diego | Questions + reference answers |
| `meta_Cell_Phones_and_Accessories.json.gz` | McAuley Lab (SNAP, Stanford mirror) | Product title, brand, price, description |
| `reviews_Cell_Phones_and_Accessories_5.json.gz` | McAuley Lab (SNAP, Stanford mirror) | Customer reviews ("5-core": products with ≥ 5 reviews) |

**Licence / terms:** released by the authors for academic research. Please cite:
- J. McAuley, A. Yang. *Addressing complex and subjective product-related queries with mixture-of-experts.* WWW 2016. (Q&A data)
- R. He, J. McAuley. *Ups and downs: Modeling the visual evolution of fashion trends with one-class collaborative filtering.* WWW 2016. (reviews & metadata)
- J. McAuley, C. Targett, Q. Shi, A. van den Hengel. *Image-based recommendations on styles and substitutes.* SIGIR 2015. (reviews & metadata)

## What's in the processed files

**`train.csv` / `val.csv` / `test.csv`**: one row per question

| Column | Meaning | Example |
|---|---|---|
| `qid` | Our question ID | `q00042` |
| `asin` | Amazon product ID | `1466736038` |
| `product_title` | Product name | *Samsung Galaxy S III I747 New Unlocked 16GB - Blue* |
| `question_type` | `yes/no` (58%) or `open-ended` (42%) | `yes/no` |
| `answer_type` | For yes/no questions: `Yes` / `No` / `Unclear` | `Yes` |
| `question` | Customer question | *will this fit the iphone 4?* |
| `answer` | Reference answer (one community answer) | *Yes* |
| `answer_kb_overlap` | Share of the answer's content words found in this product's knowledge base (empty for answers with fewer than 3 content words) | `0.67` |
| `answer_time` | Unix timestamp of the answer | `1394265600` |

**`knowledge_base.parquet`**: one row per retrievable document

| Column | Meaning |
|---|---|
| `doc_id` | `<asin>_info` or `<asin>_review_<n>` |
| `asin` | Product the document belongs to |
| `source` | `product_info` or `review` |
| `rating` | Review stars 1–5 (empty for product pages) |
| `text` | The text that will be searched and shown to the LLM |
| `split` | Which question split the product belongs to |

## How it was built (summary)

1. **Cleaned text:** decoded HTML entities, removed HTML tags, normalised whitespace.
2. **Removed** empty rows (6), duplicate product+question pairs (6,391) and non-answers like *"Sorry, not sure"* (747).
3. **Kept only RAG-ready questions:** the product must have a description/title **and** reviews (removed 49,014).
4. **Privacy:** dropped reviewer names and IDs; masked emails and phone numbers in the text.
5. **Split by product** 70/15/15, so no product appears in more than one split.

## Key statistics

| | Median words | 95th percentile |
|---|---|---|
| Question | 11 | 28 |
| Answer | 18 | 77 |
| Review | 51 | 325 |
| Product description | 96 | 296 |

- Questions per product: capped at 10 by the source; 54% of products have exactly 10.
- Reviews per product: median 14, max 836 (176 products have 100+).
- Review ratings are skewed positive: 56% 5-star, 13% 1–2 star.
- For 62% of checkable answers, at least half of the answer's content words appear in the product's knowledge base; for 10%, less than a quarter do.

## Intended use
- Developing and comparing **retrieval strategies** for product question answering (this project).
- **Not** for training models that identify reviewers, or for making claims about current products (the data is 2015 or older).

## Known limitations & biases
- **Reference answers are crowd answers:** they can be wrong, partial or opinions. Accuracy against them is a noisy estimate.
- **Unclear yes/no labels:** the source's automatic polarity labels are *Unclear* for 45% of yes/no questions.
- **Selection bias:** keeping only products with ≥ 5 reviews favours more popular products.
- **Positive rating skew:** retrieved reviews are mostly positive, which could push answers toward "yes, it works".
- **Old products & time mismatch:** phones from 2015 or earlier; a few answers (2015) are newer than the newest reviews (2014).
- **English, US marketplace only.**

## Privacy
| Item | Action |
|---|---|
| Reviewer name / ID | Removed |
| Emails in text | Masked as `[EMAIL]` (92 in answers, 35 in reviews, 5 in descriptions) |
| Phone numbers in text | Masked as `[PHONE]` (44 in answers, 19 in reviews, 10 in descriptions) |
| Questions & answers | No user identifiers in the source |
| Raw data | Kept locally in `data/raw/`, not committed to Git |
