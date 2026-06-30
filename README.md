# Offline Multilingual Medical Information Chatbot

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/aayushML-tech/offline-medical-chatbot/blob/main/medical_chatbot.ipynb)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.8+](https://img.shields.io/badge/python-3.8%2B-blue.svg)](https://www.python.org/)

A lightweight, **fully offline** medical-information chatbot. The user describes how they feel (in English or Hindi), and the bot replies with possible causes, self-care suggestions, which type of doctor to consult, and warning signs — along with a confidence score and a safety disclaimer.

It runs entirely on a local knowledge base with **no OpenAI key, no paid API, and no LangChain**. The "intelligence" combines a small neural embedding model for understanding meaning with hand-written rules for building safe, structured answers.

> **Disclaimer:** This is an educational project that provides general health information only. It is **not** a medical device and must not be used for diagnosis or treatment. Always consult a qualified healthcare professional.

---

## Features

- **Fully offline core** — built-in knowledge base; the English path needs no internet at inference time.
- **Bilingual** — English and Hindi (Hindi via translate-in / translate-out).
- **Hybrid retrieval** — combines FAISS dense vector search (semantic) with TF-IDF keyword search (lexical) so it catches both paraphrases and exact terms.
- **Fuzzy symptom extraction** — tolerates typos and word variants (e.g. "hedache" → "headache").
- **Emergency detection** — red-flag phrases override the normal flow and direct the user to urgent care.
- **Multi-factor confidence score** — a transparent heuristic that reflects how much information the system had to work with.

---

## How it works

Each message flows through five stages:

```
user text
   │
   ├─► translate to English (if Hindi)
   ├─► extract_entities()  ──►  symptoms + severity + emergency flag
   ├─► retrieve()          ──►  FAISS vector search  +  TF-IDF keyword search
   ├─► generate_answer()   ──►  structured answer built from the knowledge base
   ├─► confidence()        ──►  a score from 30–98
   └─► translate back (if Hindi) + disclaimer  ──►  reply
```

**Tech stack:** Python, Sentence-Transformers (`all-MiniLM-L6-v2`, 384-dim embeddings), FAISS, scikit-learn (TF-IDF), fuzzywuzzy, deep-translator, pandas.

---

## Run it in Google Colab (recommended)

1. Click the **"Open in Colab"** badge at the top of this README.
2. Run the first cell to install dependencies.
3. Run the second cell to start the chatbot, then type your symptoms in the input box.

## Run it locally

```bash
git clone https://github.com/aayushML-tech/offline-medical-chatbot.git
cd offline-medical-chatbot
pip install -r requirements.txt
python medical_chatbot.py
```

The first run downloads the embedding model (~80 MB) once.

**Example session:**

```
You: I have a severe headache and feel nauseous

WHAT THIS MIGHT BE:
- Headache: Pain in the head or neck region...
- Nausea: A feeling of sickness with an urge to vomit.

POSSIBLE CAUSES:
- Migraine
- ...

Confidence: 88%
DISCLAIMER: This tool gives general health information only...
```

---

## Project structure

```
offline-medical-chatbot/
├── medical_chatbot.py      # main script (knowledge base + chatbot class)
├── medical_chatbot.ipynb   # Colab notebook version
├── requirements.txt        # dependencies
├── LICENSE                 # MIT
└── README.md
```

---

## Limitations (by design)

- The knowledge base covers a set of **common conditions**; it is structured so adding more is just extending a dictionary.
- Symptom, severity, and emergency detection are **rule-based** (keyword + fuzzy matching), not a trained classifier — predictable and transparent, but limited to anticipated phrasing.
- Answers are **template-based**, so the bot never fabricates medical claims, but it also can't reason beyond what's in the knowledge base.
- The confidence score is a **heuristic**, not a statistically calibrated probability.
- Hindi support uses online translation, so that path is not fully offline; English is.

---

## License

Released under the [MIT License](LICENSE).
