# SAVIS‑style Web Attention Explorer

A minimal **Streamlit** app that reproduces the core idea of **Inter‑Sentence Attention (ISA)** — aggregating token‑level attention to sentence‑level signals using **max over layers and heads**, inspired by SAVIS (NAACL 2025 Demo).

## Features
- Paste any text (ideally with **reasoning steps**).
- See an **ISA heatmap** (sentence × sentence).
- Drill down to a **token‑level** heatmap for any sentence pair.
- Choose a small HF model (`distilbert-base-uncased` recommended).

## Install & Run
```bash
python -m venv .venv && source .venv/bin/activate  # (Windows: .venv\Scripts\activate)
pip install -r requirements.txt
streamlit run app.py
```
![Demo](demo.gif)

## Notes
- This demo caps the input length for speed.
- Sentence splitting is heuristic; for production, swap in spaCy or Stanza.
- For generation+analysis, add a small generator model and pass its attentions similarly.
