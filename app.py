from fastapi import FastAPI, UploadFile, File, Form
import pickle
import re
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from typing import List

app = FastAPI(title="AI Resume Screening System")

# Load trained models
tfidf = pickle.load(open("tfidf.pkl", "rb"))
clf = pickle.load(open("clf.pkl", "rb"))
encoder = pickle.load(open("encoder.pkl", "rb"))

# ------------------ NLP CLEANING ------------------
def clean_resume(text):
    text = re.sub(r"http\S+", " ", text)
    text = re.sub(r"@\S+", " ", text)
    text = re.sub(r"[^a-zA-Z ]", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.lower()

# ------------------ SKILL LIST ------------------
SKILLS = [
    "python", "machine learning", "deep learning", "sql", "nlp",
    "tensorflow", "pytorch", "data science", "computer vision",
    "fastapi", "flask", "statistics"
]

# ------------------ SKILL EXTRACTION ------------------
def extract_skills(text):
    found = [skill for skill in SKILLS if skill in text]
    return list(set(found))

# ------------------ MATCH SCORE LOGIC ------------------
def calculate_match_score(resume_text, jd_text):
    resume_vec = tfidf.transform([resume_text])
    jd_vec = tfidf.transform([jd_text])

    similarity = cosine_similarity(resume_vec, jd_vec)[0][0]

    resume_skills = extract_skills(resume_text)
    jd_skills = extract_skills(jd_text)

    matched_skills = list(set(resume_skills) & set(jd_skills))
    missing_skills = list(set(jd_skills) - set(resume_skills))

    skill_score = len(matched_skills) / max(len(jd_skills), 1)

    final_score = (
        similarity * 60 +
        skill_score * 40
    )

    return {
        "final_score": round(final_score, 2),
        "similarity_score": round(similarity * 100, 2),
        "skill_match_percent": round(skill_score * 100, 2),
        "matched_skills": matched_skills,
        "missing_skills": missing_skills
    }

# ------------------ API: SINGLE RESUME MATCH ------------------
@app.post("/match_score")
async def match_resume(
    resume: UploadFile = File(...),
    job_description: str = Form(...)
):
    resume_text = clean_resume((await resume.read()).decode("utf-8"))
    jd_text = clean_resume(job_description)

    score_data = calculate_match_score(resume_text, jd_text)

    category_id = clf.predict(tfidf.transform([resume_text]).toarray())
    category = encoder.inverse_transform(category_id)[0]

    return {
        "predicted_category": category,
        "match_analysis": score_data
    }

# ------------------ API: MULTIPLE RESUME RANKING ------------------
@app.post("/rank_resumes")
async def rank_resumes(
    resumes: List[UploadFile] = File(...),
    job_description: str = Form(...),
    top_n: int = 5
):
    jd_text = clean_resume(job_description)
    results = []

    for resume in resumes:
        text = clean_resume((await resume.read()).decode("utf-8"))
        score_data = calculate_match_score(text, jd_text)

        results.append({
            "resume_name": resume.filename,
            "match_score": score_data["final_score"],
            "matched_skills": score_data["matched_skills"],
            "missing_skills": score_data["missing_skills"]
        })

    ranked = sorted(results, key=lambda x: x["match_score"], reverse=True)

    return {
        "total_resumes": len(resumes),
        "top_candidates": ranked[:top_n]
    }

# ------------------ ROOT ------------------
@app.get("/")
def home():
    return {"message": "AI Resume Screening API is running"}
