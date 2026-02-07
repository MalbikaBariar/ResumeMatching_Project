# AI-Powered Resume Screening & Job Matching System

## Project Overview
## This project implements an AI-powered Resume Screening and Job Matching System that simulates a real-world Applicant Tracking System (ATS). The system analyzes resumes using Natural Language Processing (NLP) and Machine Learning techniques, matches them against a given Job Description (JD), generates a match score, ranks multiple resumes, and provides explainable insights for decision-making.

## The backend is built using **FastAPI**, making the solution production-ready and API-driven.



## Key Objectives
## - Automatically analyze and classify resumes
## - Match resumes with job descriptions using semantic similarity
## - Generate a realistic match score (0–100)
## - Rank multiple resumes based on relevance
## - Provide explainable AI outputs (matched and missing skills)
## - Expose all functionality via REST APIs



## Features Implemented

### 1. Resume Parsing & NLP Pipeline
## - Resume text cleaning and normalization
## - Removal of URLs, symbols, and noise
## - TF-IDF vectorization for text representation



### 2. Resume Classification
## - Machine Learning model (SVM – OneVsRest)
## - Predicts job category (e.g., Data Science, ML, etc.)
## - Label encoding for category mapping



### 3. Resume–Job Description Matching
## - Semantic similarity using **TF-IDF + Cosine Similarity**
## - Compares resume content with job description text



### 4. Match Score Generation (0–100)
## The final match score is computed using:
## - Resume–JD similarity score
## - Skill match percentage

## Weighted scoring logic ensures realistic ATS-style evaluation.



### 5. Resume Ranking System (Multi-Resume Support)
## - Upload **multiple resumes at once**
## - Compute match score for each resume
## - Rank resumes in descending order
## - Return **Top-N candidates** based on `top_n` parameter



### 6. Explainable AI Component
## For transparency, the system provides:
## - Matched skills
## - Missing skills
## - Skill match percentage
## - Clear reasoning behind the final score

## This makes the system interview-ready and HR-friendly.





## Interactive API documentation available via Swagger UI.



## Technologies Used
## - Python
## - FastAPI
## - Scikit-learn
## - NLP (TF-IDF, Regex-based preprocessing)
## - Machine Learning (SVM)
## - Pickle (model persistence)
## - Uvicorn (server)



## How to Run the Project

### 1. Install Dependencies
## bash
## pip install fastapi uvicorn scikit-learn python-multipart

## start the server
## uvicorn app:app --reload

## Open Swagger UI
## http://127.0.0.1:8000/docs

## Swagger UI Design: ScreenShot/1sttt.png
## Matching Score:ScreenShot/2nddd.png
## Upload file to Rank Resume :ScreenShot/3rdd.png
## Rank Resume :ScreenShot/4thhh.png
## API Execution:ScreenShot/5thh.png


