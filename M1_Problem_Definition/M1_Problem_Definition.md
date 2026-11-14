# M1: Problem Definition & Business Case

**Project:** Answering Amazon customer questions with Retrieval-Augmented Generation (RAG)
**Track:** Industry
**Submitted idea:** *Build an NLP system that answers Amazon customer questions. Investigate how different RAG/retrieval strategies affect the accuracy, robustness, and hallucination rate of customer-support question answering.*

---

## 1. Problem Brief

### The problem
Before buying, shoppers ask questions on Amazon product pages, such as *"Will this case fit my Galaxy S5?"* or *"Does this charger work with an iPhone 6?"*. Today these questions are answered by **other customers or sellers, whenever someone gets around to it**. That means:

- **Waiting:** the shopper has to come back later, and may leave and buy elsewhere.
- **No answer at all:** questions on less popular products often go unanswered.
- **Unreliable answers:** volunteer answers can be wrong, vague or contradictory.

Often the answer **is already on the page**, in the product description or in one of hundreds of reviews. Nobody has time to read all of them.

### Our solution
An **AI question-answering assistant** that answers instantly:

1. **Retrieve:** search the product's description and customer reviews for the passages that matter.
2. **Generate:** give those passages to an LLM (**Gemini 3.8 Flash**) and ask it to answer *only from that evidence*.
3. **Abstain:** if the evidence doesn't contain the answer, reply *"I'm not sure, here's what we know…"* instead of making something up.

```
Customer question ──► Retriever ──► top-k passages ──► Gemini 3.8 Flash ──► Answer (or "not sure")
                         ▲            (description + reviews)
                 Knowledge base
```

### What makes this a project and not just an app
The submitted idea asks a research-style question. We will **compare retrieval strategies** and measure how each one affects **accuracy, robustness and hallucination**:

| # | Strategy | Idea |
|---|---|---|
| S0 | **No retrieval** (LLM only) | Reference point: how much does the LLM know or make up by itself? |
| S1 | **Keyword search** (BM25) | Matches exact words, which suits model names like "S5" or "iPhone 6" |
| S2 | **Semantic search** (embeddings) | Matches meaning: "battery life" ≈ "how long does it last" |
| S3 | **Hybrid** (BM25 + embeddings) | Combines both |

Building and comparing these is the work of M3 and M4. M1 only fixes *what* we compare and *how* we will judge it.

### Scope
- **In scope:** product questions (features, compatibility, quality, usage) in the **Cell Phones & Accessories** category, answered from the product description and reviews.
- **Out of scope:** order-specific support (tracking, refunds, account problems). That needs private customer data, which we don't have and shouldn't use.
  *(We also considered the Kaggle "Customer Support on Twitter" dataset. Most of its replies are "please DM us your order number", which gives RAG nothing to retrieve, and it contains many personal user handles. So we did not use it.)*

---

## 2. User Identification

| User | Who they are | What they need from the system |
|---|---|---|
| **Shopper** (primary) | Customer on a product page, about to buy | A fast, correct answer, and an honest "not sure" when the information isn't there |
| **Customer-support agent** (secondary) | Amazon / seller support staff | A suggested answer **with evidence** they can check and send, instead of searching reviews by hand |
| **Seller / brand** (secondary) | Owns the product listing | Insight into which questions the listing *can't* answer, so the description can be improved |

**Example user story:**
> *As a shopper with a Galaxy S4, I want to ask "will this case fit my S4?" and get an immediate answer with a quote from a review, so that I can buy with confidence instead of waiting days for someone to reply.*

---

## 3. Business Objective

> **Answer customer product questions instantly and reliably, without inventing facts, so that shoppers buy with confidence and support teams handle fewer repetitive questions.**

| Business goal | How the system helps |
|---|---|
| **Higher conversion** | No waiting: shoppers get answers while they're still on the page |
| **Fewer returns** | Correct compatibility answers mean fewer "doesn't fit" returns |
| **Lower support cost** | Repetitive questions are answered automatically, so agents focus on hard cases |
| **Trust** | The system shows its evidence and says "not sure" rather than guessing. A *wrong* confident answer is worse than *no* answer, because it causes returns and complaints. |

That last point is why **hallucination rate** is a first-class metric in this project, not an afterthought.

---

## 4. Success Metrics

The targets below are **initial targets**. We will review them once the M3 baseline numbers are in. Data facts quoted here come from M2.

### Model metrics

| What we measure | Metric | How | Target |
|---|---|---|---|
| **Retrieval quality** | Evidence Recall@5 | Share of questions where the top-5 retrieved passages contain the answer's key words | ≥ 70% |
| **Accuracy: yes/no questions** | Accuracy on questions with a clear Yes/No answer | Compare predicted yes/no with the reference | ≥ 80% (*"always say Yes" already gets 73%, so this is the bar to beat*) |
| **Accuracy: open questions** | Judged correctness | **Gemini 3.5 Flash** acts as a judge: is the answer consistent with the reference answer? Spot-checked by us on 100 examples | ≥ 60% correct or partly correct |
| **Hallucination** | Unsupported-claim rate | Judge checks: does the answer contain claims *not* supported by the retrieved passages? | ≤ 10% |
| **Robustness** | Accuracy drop on noisy questions | Re-ask test questions with typos, slang or paraphrases | Drop ≤ 5 points |
| **Honest abstention** | "Not sure" rate when the evidence is missing | Measured on questions whose answer is *not* in the knowledge base (~10% of data, from M2) | Abstains on ≥ 50% of these |

*Why a different model as judge?* Using Gemini 3.5 Flash to judge Gemini 3.8 Flash's answers means a model never grades its own answers.

### Business / system metrics

| Metric | Target |
|---|---|
| **Response time** (95th percentile) | ≤ 5 seconds |
| **Coverage**: share of questions answered confidently (not "not sure") | ≥ 70% |
| **Cost per answer** | Tracked per strategy; the cheapest strategy that meets the quality targets wins |

---

## 5. Feasibility Analysis

### Data ✅
- **Public, well-known dataset:** Amazon Question/Answer data + product metadata + reviews (McAuley Lab, UC San Diego), used in many research papers.
- **Size after cleaning (M2):** **29,707 questions** on **3,614 products**, with **108,788 knowledge-base documents** (3,614 product pages + 105,174 reviews).
- Every kept question has a **reference answer** to grade against and **evidence** to retrieve from.

### Technology ✅
| Part | Tool | Status |
|---|---|---|
| Answer generation | **Gemini 3.8 Flash** (Google Gemini API) | API key tested and working (26 Oct 2026) |
| Judge (evaluation) | **Gemini 3.5 Flash** | Tested and working |
| Keyword search | BM25 (`rank-bm25`) | Free, runs on a laptop |
| Semantic search | Sentence-embedding model | Free, runs on a laptop |
| Data processing | Python, pandas, scikit-learn | Done in M2; the full pipeline runs in under a minute |

### Cost & compute ✅
- Retrieval runs **locally** on a laptop; no GPU needed.
- LLM calls: we evaluate each strategy on a **fixed sample of 500 test questions**. 4 strategies × 500 answers, plus judge calls, is a few thousand short API calls, which is affordable within the Gemini API limits.

### Risks & mitigations

| Risk | Impact | Mitigation |
|---|---|---|
| Reference answers are community answers and can themselves be wrong | Unfair accuracy scores | Use the judge for "consistent with" rather than exact match; manually check 100 cases |
| 45% of yes/no answers have *unclear* polarity in the dataset | Fewer clean yes/no labels | Measure yes/no accuracy only on the 9,436 clear cases |
| Data is from 2006–2015 (older phones) | Not up to date | Fine for comparing *methods*; the pipeline works on any newer catalogue |
| LLM-as-judge can be biased | Wrong hallucination numbers | Different judge model, fixed prompt, human spot-check |
| API rate limits / outages | Slow experiments | Cache every response to disk, use small fixed samples, retry with back-off |

### Ethics & privacy
Reviewer names and IDs are **removed**, and emails and phone numbers inside text are **masked** (details in M2). Only public, anonymised text is sent to the Gemini API. The API key is stored in a local `.env` file and never committed to Git.

### Plan

| Milestone | Deliverable |
|---|---|
| **M1** | Problem definition & business case *(this document)* |
| **M2** | Clean, leak-free dataset + knowledge base |
| **M3** | Baseline (S0 no-retrieval, S1 BM25) + candidate strategies (S2 semantic, S3 hybrid) with an experiment log |
| **M4** | Full evaluation: accuracy, hallucination, robustness tests, improvements |
| **M5** | Deployed prototype (web app / API) with monitoring & failure handling |
| **M6** | Final demo, technical report, business presentation |

**Verdict: feasible.** The data is available and already cleaned, the tools are free or tested, and the compute fits on a laptop plus API calls.
