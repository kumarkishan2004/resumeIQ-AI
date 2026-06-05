# ResumeIQ AI

ResumeIQ AI is a Django web application for real-time resume analysis against a job description. It extracts text from PDF/DOCX uploads, performs NLP-style information extraction, compares resume and job description semantics, predicts an ATS-style score, and generates feedback and interview questions.

## Features

- PDF and DOCX resume upload with in-memory processing
- Resume information extraction: contact details, skills, education, projects, and experience
- Job description analysis with skill normalization
- Semantic similarity using Sentence Transformers when available, with TF-IDF fallback
- Skill gap analysis with matched and missing skills
- ATS-style score and explanation
- Optional Gemini API feedback with deterministic fallback suggestions
- Interview questions generated from extracted skills and projects
- Modern responsive Tailwind dashboard

## Setup

```bash
python -m pip install -r requirements.txt
python manage.py migrate
python manage.py runserver
```

Optional Gemini integration:

```bash
set GEMINI_API_KEY=your_api_key_here
```

Optional transformer embeddings:

```bash
set RESUMEIQ_USE_TRANSFORMERS=1
```

The app falls back to TF-IDF semantic similarity when the Sentence Transformers model is not locally available, which keeps local development fast and avoids implicit model downloads.

Optional spaCy model:

```bash
python -m spacy download en_core_web_sm
```

The app does not permanently store uploaded resumes, embeddings, or NLP outputs.
