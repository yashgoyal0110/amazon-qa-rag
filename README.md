# Amazon Customer-Question Answering with RAG

NLP course project, **Industry Track** · **Yash Goyal** (Enrollment No. 230048)

> Build an NLP system that answers Amazon customer questions, and investigate how different RAG/retrieval strategies affect the accuracy, robustness and hallucination rate of customer-support question answering.

A shopper on a product page asks a question ("Will this fit my Galaxy S4?"). The system searches **that product's** description and customer reviews, and **Gemini 3.8 Flash** answers using only that evidence, or says clearly when the information is not there. We compare four ways of finding the evidence:

| | Strategy | How evidence is found |
|---|---|---|
| S0 | No retrieval | the LLM answers from its own knowledge |
| S1 | BM25 | keyword search |
| S2 | Semantic | Gemini embeddings (meaning-based search) |
| S3 | **Hybrid** (final) | BM25 + semantic, Reciprocal Rank Fusion |

Answers are graded by a different model, **Gemini 3.5 Flash** (LLM-as-judge), against the community's reference answers.

**Result (500 unseen test questions):** retrieval raises judged accuracy from 74% to 90% and cuts answers with unsupported claims from 74% to 12% (1% among evidence-based answers). BM25, semantic and hybrid retrieval are statistically tied; the hybrid is the most robust to typos and paraphrases (worst drop 1.3 points). Details in the [final report](M6_Final_Delivery/Final_Report.pdf).

## Milestones

| Milestone | Where |
|---|---|
| **M1** Problem definition & business case | [M1_Problem_Definition.md](M1_Problem_Definition/M1_Problem_Definition.md) |
| **M2** Data understanding & preparation | [M2 notebook](M2_Data_Preparation/M2_Data_Preparation.ipynb) · [report](M2_Data_Preparation/M2_Report.md) · [data card](M2_Data_Preparation/Data_Card.md) |
| **M3** Baseline & model development | [M3 notebook](M3_Model_Development/M3_Model_Development.ipynb) · [experiment log](experiments/experiment_log.csv) |
| **M4** Evaluation & optimisation | [M4 notebook](M4_Evaluation_Optimization/M4_Evaluation_Optimization.ipynb) |
| **M5** Deployment prototype | [app/](app/) · [M5_Deployment.md](M5_Deployment/M5_Deployment.md) |
| **M6** Final delivery | [Final report (PDF)](M6_Final_Delivery/Final_Report.pdf) / [DOCX](M6_Final_Delivery/Final_Report.docx) · [slides (HTML)](M6_Final_Delivery/Presentation.html) / [PDF](M6_Final_Delivery/Presentation.pdf) / [PPTX](M6_Final_Delivery/Presentation.pptx) · [speaker script](M6_Final_Delivery/Presentation_Script.md) |

## Project structure

```
nlp/
├── ragqa/                         the RAG system (Python package)
│   ├── config.py                  all settings + the final configuration
│   ├── data.py                    loads M2 outputs, splits documents into passages
│   ├── retrievers.py              S0 none · S1 BM25 · S2 semantic · S3 hybrid (RRF)
│   ├── embeddings.py              Gemini embedding API client (cached)
│   ├── llm.py                     Gemini client: retries, timeouts, JSON output, disk cache
│   ├── prompts.py                 versioned prompts (v1, v2, v3) and the judge prompt
│   ├── pipeline.py                retrieve -> answer, with failure fallback
│   ├── judge.py                   LLM-as-judge (Gemini 3.5 Flash)
│   ├── perturb.py                 typos / casual / paraphrase for robustness tests
│   ├── evaluate.py                metrics, experiment runner, experiment log
│   └── __main__.py                command-line inference
├── app/                           FastAPI web app + REST API + monitoring dashboard (M5)
├── scripts/                       load test, offline quality monitor
├── tests/                         unit tests (pytest, no API calls)
├── experiments/
│   ├── experiment_log.csv         one row per experiment: config, metrics, date, git commit
│   └── runs/                      per-question outputs of every experiment
├── M1_Problem_Definition/ … M5_Deployment/       milestone documents and notebooks
├── M6_Final_Delivery/             final report (PDF/DOCX/MD), slides (HTML/PDF/PPTX), speaker script
├── PROJECT_GUIDE.md               plain-English guide to the whole project + viva questions
├── data/                          created by the M2 notebook (not in Git)
├── Dockerfile
└── requirements.txt
```

## How to run

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
echo "GEMINI_API_KEY=your-key" > .env

# 1. data (downloads ~150 MB, about 1 minute)
jupyter nbconvert --to notebook --execute --inplace M2_Data_Preparation/M2_Data_Preparation.ipynb

# 2. ask a question from the terminal
python -m ragqa --asin 6073894996 "Can it charge an iPad?"

# 3. web app + API (open http://localhost:8000, monitoring at /monitor, API docs at /docs)
python scripts/precompute_embeddings.py     # one-time, ~12 min, makes answers faster
uvicorn app.main:app --port 8000

# 4. tests
python -m pytest -q
```

Docker: `docker build -t amazon-qa . && docker run -p 8000:8000 -e GEMINI_API_KEY=... -v "$PWD/data:/app/data" amazon-qa`

## Data
Amazon Question/Answer data, product metadata and reviews by the McAuley Lab, UC San Diego, used for academic research. See the [data card](M2_Data_Preparation/Data_Card.md) for citations.
