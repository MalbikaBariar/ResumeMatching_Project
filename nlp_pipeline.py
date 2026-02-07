import re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

SKILLS = [
    "python", "machine learning", "data science",
    "sql", "statistics", "deep learning",
    "nlp", "tensorflow", "pandas"
]

def clean_text(text: str) -> str:
    text = text.lower()
    text = re.sub(r"[^a-zA-Z ]", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()

def extract_skills(text: str):
    text = text.lower()
    return [skill for skill in SKILLS if skill in text]

def similarity_score(resume_text, jd_text):
    vectorizer = TfidfVectorizer()
    vectors = vectorizer.fit_transform([resume_text, jd_text])
    return cosine_similarity(vectors[0], vectors[1])[0][0]

def match_score(resume_text, jd_text):
    resume_clean = clean_text(resume_text)
    jd_clean = clean_text(jd_text)

    sim = similarity_score(resume_clean, jd_clean)

    resume_skills = extract_skills(resume_text)
    jd_skills = extract_skills(jd_text)

    matched = list(set(resume_skills) & set(jd_skills))
    missing = list(set(jd_skills) - set(resume_skills))

    skill_percent = (len(matched) / len(jd_skills)) * 100 if jd_skills else 0

    final_score = (sim * 60) + (skill_percent * 0.4)

    return {
        "final_score": round(final_score, 2),
        "similarity_score": round(sim * 100, 2),
        "skill_match_percent": round(skill_percent, 2),
        "matched_skills": matched,
        "missing_skills": missing
    }
