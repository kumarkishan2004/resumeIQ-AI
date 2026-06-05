import io
import math
import os
import re
from collections import Counter
from dataclasses import dataclass
from typing import Iterable

from docx import Document


SKILL_ALIASES = {
    "amazon web services": "AWS",
    "aws": "AWS",
    "bert": "BERT",
    "ci/cd": "CI/CD",
    "django framework": "Django",
    "docker": "Docker",
    "ec2": "AWS",
    "express.js": "Express",
    "fastapi": "FastAPI",
    "gcp": "GCP",
    "github actions": "GitHub Actions",
    "java script": "JavaScript",
    "javascript": "JavaScript",
    "k8s": "Kubernetes",
    "kubernetes": "Kubernetes",
    "llama": "Llama",
    "machine learning": "Machine Learning",
    "mongodb": "MongoDB",
    "ms sql": "SQL",
    "mysql": "SQL",
    "natural language processing": "NLP",
    "next.js": "Next.js",
    "node": "Node.js",
    "node js": "Node.js",
    "node.js": "Node.js",
    "postgres": "PostgreSQL",
    "postgresql": "PostgreSQL",
    "pytorch": "PyTorch",
    "react js": "React",
    "react.js": "React",
    "reactjs": "React",
    "rest api": "REST API",
    "scikit learn": "Scikit-learn",
    "sklearn": "Scikit-learn",
    "sqlite": "SQL",
    "tailwind": "Tailwind CSS",
    "tensorflow": "TensorFlow",
    "typescript": "TypeScript",
}

CANONICAL_SKILLS = sorted(
    set(SKILL_ALIASES.values())
    | {
        "Agile",
        "Angular",
        "API",
        "Azure",
        "C",
        "C++",
        "C#",
        "CSS",
        "Django",
        "Docker",
        "Flask",
        "Git",
        "GraphQL",
        "HTML",
        "Java",
        "Jenkins",
        "Jira",
        "Kubernetes",
        "Linux",
        "Microservices",
        "NLP",
        "NoSQL",
        "NumPy",
        "Pandas",
        "Python",
        "Redis",
        "Redux",
        "Selenium",
        "SQL",
        "Tableau",
        "Vue",
    }
)

SECTION_PATTERNS = {
    "education": r"(education|academic background|qualification)",
    "projects": r"(projects|portfolio|selected work)",
    "experience": r"(experience|employment|work history|professional experience|internship)",
}


@dataclass
class AnalysisResult:
    contact: dict
    resume_skills: list[str]
    jd_skills: list[str]
    matched_skills: list[str]
    missing_skills: list[str]
    semantic_similarity: float
    skill_match_percentage: float
    ats_score: int
    ats_explanation: str
    suggestions: dict
    interview_questions: dict
    summary: str
    career_path: dict
    sections: dict


def extract_resume_text(uploaded_file) -> str:
    filename = uploaded_file.name.lower()
    data = uploaded_file.read()
    if filename.endswith(".docx"):
        return _extract_docx(data)
    if filename.endswith(".pdf"):
        text = _extract_pdf_with_pdfplumber(data)
        if text.strip():
            return text
        return _extract_pdf_with_pymupdf(data)
    raise ValueError("Only PDF and DOCX files are supported.")


def _extract_docx(data: bytes) -> str:
    document = Document(io.BytesIO(data))
    paragraphs = [paragraph.text for paragraph in document.paragraphs if paragraph.text.strip()]
    table_text = []
    for table in document.tables:
        for row in table.rows:
            table_text.extend(cell.text for cell in row.cells if cell.text.strip())
    return "\n".join(paragraphs + table_text)


def _extract_pdf_with_pdfplumber(data: bytes) -> str:
    try:
        import pdfplumber
    except ImportError:
        return ""

    with pdfplumber.open(io.BytesIO(data)) as pdf:
        return "\n".join(page.extract_text() or "" for page in pdf.pages)


def _extract_pdf_with_pymupdf(data: bytes) -> str:
    try:
        import fitz
    except ImportError as exc:
        raise ValueError("PDF support requires pdfplumber or PyMuPDF to be installed.") from exc

    with fitz.open(stream=data, filetype="pdf") as document:
        return "\n".join(page.get_text() for page in document)


def analyze_resume_match(resume_text: str, job_description: str) -> AnalysisResult:
    raw_resume_text = resume_text or ""
    resume_text = clean_text(resume_text)
    job_description = clean_text(job_description)
    contact = extract_contact_info(raw_resume_text)
    sections = extract_sections(raw_resume_text)
    resume_skills = extract_skills(raw_resume_text)
    jd_skills = extract_skills(job_description)
    matched = sorted(set(resume_skills) & set(jd_skills))
    missing = sorted(set(jd_skills) - set(resume_skills))
    semantic_similarity = calculate_semantic_similarity(resume_text, job_description)
    skill_match = (len(matched) / len(jd_skills) * 100) if jd_skills else 0
    project_relevance = section_relevance(sections.get("projects", ""), job_description)
    experience_relevance = section_relevance(sections.get("experience", ""), job_description)
    keyword_score = keyword_coverage(resume_text, job_description)
    ats_score = calculate_ats_score(skill_match, semantic_similarity, project_relevance, experience_relevance, keyword_score)
    explanation = build_ats_explanation(skill_match, semantic_similarity, project_relevance, experience_relevance, keyword_score)
    suggestions = generate_ai_feedback(resume_text, job_description, ats_score, matched, missing)
    questions = generate_interview_questions(resume_skills, sections.get("projects", ""), job_description)
    summary = generate_candidate_summary(contact, resume_skills, sections)
    career_path = predict_career_path(resume_skills, missing)

    return AnalysisResult(
        contact=contact,
        resume_skills=resume_skills,
        jd_skills=jd_skills,
        matched_skills=matched,
        missing_skills=missing,
        semantic_similarity=round(semantic_similarity * 100, 1),
        skill_match_percentage=round(skill_match, 1),
        ats_score=ats_score,
        ats_explanation=explanation,
        suggestions=suggestions,
        interview_questions=questions,
        summary=summary,
        career_path=career_path,
        sections=sections,
    )


def clean_text(text: str) -> str:
    return re.sub(r"\s+", " ", text or "").strip()


def extract_contact_info(text: str) -> dict:
    email_match = re.search(r"[\w.+-]+@[\w-]+\.[\w.-]+", text)
    phone_match = re.search(r"(\+?\d[\d\s().-]{8,}\d)", text)
    lines = [line.strip() for line in re.split(r"[\n\r]+", text) if line.strip()]
    name = infer_name(lines, text)
    return {
        "name": name,
        "email": email_match.group(0) if email_match else "Not detected",
        "phone": phone_match.group(0).strip() if phone_match else "Not detected",
    }


def infer_name(lines: list[str], text: str) -> str:
    try:
        import spacy

        nlp = spacy.load("en_core_web_sm")
        doc = nlp(" ".join(lines[:3]) or text[:250])
        for entity in doc.ents:
            if entity.label_ == "PERSON" and len(entity.text.split()) <= 4:
                return entity.text
    except Exception:
        pass

    for line in lines[:5]:
        clean = re.sub(r"[^A-Za-z\s]", "", line).strip()
        if 2 <= len(clean.split()) <= 4 and not any(token.lower() in clean.lower() for token in ["resume", "curriculum", "email"]):
            return clean
    return "Not detected"


def extract_sections(text: str) -> dict:
    sections = {key: "" for key in SECTION_PATTERNS}
    section_regex = re.compile(
        r"(?P<title>education|academic background|qualification|projects|portfolio|selected work|experience|employment|work history|professional experience|internship)",
        re.IGNORECASE,
    )
    matches = list(section_regex.finditer(text))
    for index, match in enumerate(matches):
        title = match.group("title").lower()
        start = match.end()
        end = matches[index + 1].start() if index + 1 < len(matches) else len(text)
        for section, pattern in SECTION_PATTERNS.items():
            if re.search(pattern, title, re.IGNORECASE):
                sections[section] = text[start:end].strip()[:1200]
    return sections


def extract_skills(text: str) -> list[str]:
    normalized_text = normalize_text(text)
    found = set()
    for alias, canonical in SKILL_ALIASES.items():
        if re.search(rf"(?<![a-z0-9]){re.escape(alias)}(?![a-z0-9])", normalized_text):
            found.add(canonical)

    for skill in CANONICAL_SKILLS:
        skill_norm = normalize_text(skill)
        if re.search(rf"(?<![a-z0-9]){re.escape(skill_norm)}(?![a-z0-9])", normalized_text):
            found.add(skill)

    keyword_hits = keyword_extract(text)
    for token in keyword_hits:
        canonical = SKILL_ALIASES.get(normalize_text(token))
        if canonical:
            found.add(canonical)
    return sorted(found)


def normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", text.lower().replace("-", " ")).strip()


def keyword_extract(text: str) -> list[str]:
    try:
        import nltk
        from nltk import pos_tag, word_tokenize

        tokens = [token for token in word_tokenize(text) if re.match(r"^[A-Za-z][A-Za-z.+#-]+$", token)]
        tagged = pos_tag(tokens)
        return [word for word, pos in tagged if pos.startswith("NN") or pos.startswith("JJ")]
    except Exception:
        return re.findall(r"\b[A-Za-z][A-Za-z.+#-]{2,}\b", text)


def calculate_semantic_similarity(resume_text: str, job_description: str) -> float:
    if os.environ.get("RESUMEIQ_USE_TRANSFORMERS") != "1":
        return tfidf_similarity(resume_text, job_description)

    try:
        from sentence_transformers import SentenceTransformer, util

        model = SentenceTransformer("all-MiniLM-L6-v2", local_files_only=True)
        embeddings = model.encode([resume_text, job_description], convert_to_tensor=True)
        return max(0.0, min(1.0, float(util.cos_sim(embeddings[0], embeddings[1]).item())))
    except Exception:
        return tfidf_similarity(resume_text, job_description)


def tfidf_similarity(left: str, right: str) -> float:
    try:
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.metrics.pairwise import cosine_similarity

        vectors = TfidfVectorizer(stop_words="english", ngram_range=(1, 2)).fit_transform([left, right])
        return max(0.0, min(1.0, float(cosine_similarity(vectors[0], vectors[1])[0][0])))
    except Exception:
        left_terms = Counter(tokenize(left))
        right_terms = Counter(tokenize(right))
        shared = set(left_terms) & set(right_terms)
        numerator = sum(left_terms[t] * right_terms[t] for t in shared)
        left_norm = math.sqrt(sum(value * value for value in left_terms.values()))
        right_norm = math.sqrt(sum(value * value for value in right_terms.values()))
        return numerator / (left_norm * right_norm) if left_norm and right_norm else 0.0


def tokenize(text: str) -> list[str]:
    stopwords = {"the", "and", "for", "with", "that", "this", "from", "are", "was", "you", "your"}
    return [token for token in re.findall(r"[a-zA-Z]{3,}", text.lower()) if token not in stopwords]


def section_relevance(section_text: str, job_description: str) -> float:
    if not section_text:
        return 0.0
    return tfidf_similarity(section_text, job_description) * 100


def keyword_coverage(resume_text: str, job_description: str) -> float:
    jd_terms = set(tokenize(job_description))
    resume_terms = set(tokenize(resume_text))
    if not jd_terms:
        return 0.0
    return len(jd_terms & resume_terms) / len(jd_terms) * 100


def calculate_ats_score(skill_match: float, semantic_similarity: float, project_relevance: float, experience_relevance: float, keyword_score: float) -> int:
    score = (
        skill_match * 0.35
        + semantic_similarity * 100 * 0.25
        + project_relevance * 0.15
        + experience_relevance * 0.15
        + keyword_score * 0.10
    )
    return max(0, min(100, round(score)))


def build_ats_explanation(skill_match: float, semantic_similarity: float, project_relevance: float, experience_relevance: float, keyword_score: float) -> str:
    return (
        f"Score blends skill coverage ({skill_match:.1f}%), semantic resume-job similarity "
        f"({semantic_similarity * 100:.1f}%), project relevance ({project_relevance:.1f}%), "
        f"experience relevance ({experience_relevance:.1f}%), and keyword optimization ({keyword_score:.1f}%)."
    )


def generate_ai_feedback(resume_text: str, job_description: str, ats_score: int, matched: list[str], missing: list[str]) -> dict:
    api_key = os.environ.get("GEMINI_API_KEY")
    if api_key:
        try:
            import google.generativeai as genai

            genai.configure(api_key=api_key)
            model = genai.GenerativeModel("gemini-1.5-flash")
            prompt = (
                "Act as an ATS resume coach. Return concise bullet lists under Strengths, "
                "Weaknesses, Missing Skills, and Resume Improvement Suggestions.\n\n"
                f"ATS score: {ats_score}/100\nMatched skills: {', '.join(matched) or 'None'}\n"
                f"Missing skills: {', '.join(missing) or 'None'}\nResume:\n{resume_text[:5000]}\n"
                f"Job description:\n{job_description[:3000]}"
            )
            response = model.generate_content(prompt)
            return {"mode": "Gemini", "raw": response.text, **fallback_feedback(ats_score, matched, missing)}
        except Exception:
            pass
    return {"mode": "Local AI heuristic", **fallback_feedback(ats_score, matched, missing)}


def fallback_feedback(ats_score: int, matched: list[str], missing: list[str]) -> dict:
    strengths = [
        f"Strong alignment on {', '.join(matched[:5])}." if matched else "The resume includes transferable experience, but direct skill evidence is limited.",
        "Resume is more competitive when projects and experience clearly mirror the job language.",
    ]
    weaknesses = []
    if ats_score < 70:
        weaknesses.append("The current resume may not pass stricter ATS filters for this role.")
    if missing:
        weaknesses.append(f"Important missing or under-emphasized skills: {', '.join(missing[:6])}.")
    else:
        weaknesses.append("No major skill gaps detected from the job description.")

    improvements = [
        "Add measurable outcomes such as performance gains, user impact, revenue, cost savings, or automation time saved.",
        "Rewrite project bullets to include action, technology, architecture choice, and business result.",
    ]
    if missing:
        improvements.insert(0, f"Add credible evidence for {', '.join(missing[:4])} if you have used them.")

    return {
        "strengths": strengths,
        "weaknesses": weaknesses,
        "missing_skills": missing[:8],
        "improvements": improvements,
    }


def generate_interview_questions(skills: Iterable[str], projects: str, job_description: str) -> dict:
    selected = list(skills)[:6]
    technical = []
    templates = {
        "Python": "Explain decorators and where you used them in production-style code.",
        "Django": "How does Django middleware work, and where would you add request-level logic?",
        "React": "How do hooks change state management compared with class components?",
        "SQL": "How would you optimize a slow SQL query?",
        "Docker": "How would you containerize a Django application for deployment?",
        "AWS": "Which AWS services would you use for a scalable web application and why?",
    }
    for skill in selected:
        technical.append(templates.get(skill, f"What are the most important concepts in {skill} for this role?"))

    project_questions = [
        "Walk me through one project architecture from problem statement to deployment.",
        "What technical trade-off did you make in a project, and what would you change now?",
    ]
    if projects:
        project_questions.insert(0, "Choose a listed project and explain your exact contribution, stack, and measurable result.")

    behavioral = [
        "Describe a time you learned a new technology quickly to complete a task.",
        "Tell me about a production issue or difficult bug and how you resolved it.",
        "How do you prioritize work when requirements are ambiguous?",
    ]
    if "lead" in job_description.lower() or "mentor" in job_description.lower():
        behavioral.append("How have you mentored teammates or improved engineering practices?")

    return {"technical": technical[:6], "project": project_questions, "behavioral": behavioral}


def generate_candidate_summary(contact: dict, skills: list[str], sections: dict) -> str:
    name = contact.get("name")
    role_hint = predict_career_path(skills, [])["role"]
    skill_text = ", ".join(skills[:6]) if skills else "relevant technical skills"
    experience_note = "with project and experience evidence" if sections.get("projects") or sections.get("experience") else "with resume details ready for deeper review"
    candidate = "Candidate" if not name or name == "Not detected" else name
    return f"{candidate} appears suited for {role_hint} roles, showing {skill_text} {experience_note}."


def predict_career_path(skills: list[str], missing: list[str]) -> dict:
    skill_set = set(skills)
    if {"Python", "Django", "SQL"} & skill_set and {"React", "JavaScript"} & skill_set:
        role = "Full Stack Developer"
    elif {"Python", "Django", "FastAPI", "SQL"} & skill_set:
        role = "Backend Developer"
    elif {"React", "JavaScript", "TypeScript"} & skill_set:
        role = "Frontend Developer"
    elif {"NLP", "Machine Learning", "TensorFlow", "PyTorch"} & skill_set:
        role = "Machine Learning Engineer"
    else:
        role = "Software Developer"
    future_learning = missing[:5] or ["System Design", "Cloud Deployment", "Testing", "CI/CD"]
    return {"role": role, "future_learning": future_learning}
