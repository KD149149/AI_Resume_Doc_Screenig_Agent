---
title: AI Document Screening Agent
emoji: 🤖
colorFrom: purple
colorTo: indigo
sdk: gradio
sdk_version: 5.23.3
app_file: app.py
pinned: false
license: mit
---

# 🤖 AI Document Screening Agent

Upload any documents — **PDF, DOCX, PPTX, or TXT** — paste a job description or screening prompt, and let the agent rank candidates using a combination of **semantic AI similarity** and **strict keyword coverage**.

## ✨ Features
| Feature | Detail |
|---|---|
| **Document types** | PDF · DOCX · PPTX · TXT |
| **AI model** | `all-MiniLM-L6-v2` (Sentence-Transformers) |
| **Vector search** | FAISS IndexFlatL2 |
| **Scoring** | Semantic score × keyword coverage ratio |
| **Strict filter** | Docs with <5% keyword overlap capped at 20 pts |
| **Output** | Ranked scoreboard + visual summary |

## 🚀 How to Use
1. Paste your **Job Description** or any screening prompt in the text box.
2. Upload one or more documents.
3. Choose how many **Top N** results to highlight.
4. Click **Screen Documents** — results appear instantly.

## 📐 Scoring Formula
```
keyword_ratio  = matching_keywords / total_jd_keywords

if keyword_ratio < 0.05:
    final_score = min(semantic_score, 20)          # strict penalty
else:
    final_score = semantic_score * keyword_ratio   # blended score
```

## 🛠 Local Setup
```bash
pip install -r requirements.txt
python app.py
```

## 👩‍💻 Author
**Kajal Dadas** · kajaldadas149@gmail.com  
*This project demonstrates AI-driven recruitment automation using modern NLP techniques.*
