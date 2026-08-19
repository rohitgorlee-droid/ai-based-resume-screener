"""
AI-Based Resume Screener
-------------------------
A simple base project that scores and ranks resumes against a job
description using TF-IDF vectorization + Cosine Similarity, and
extracts matched/missing skills based on a keyword list.

Usage:
    python main.py --jd sample_data/job_description.txt --resumes sample_data/resumes --skills python,sql,aws,machine learning,communication

Folder structure expected:
    resume_screener/
        main.py
        sample_data/
            job_description.txt
            resumes/
                resume1.txt
                resume2.txt
                ...

Supports .txt and .pdf resumes (PDF requires PyPDF2, see requirements.txt)
"""

import os
import re
import argparse
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


# --------------------------------------------------------------------
# 1. Text Extraction
# --------------------------------------------------------------------
def extract_text_from_pdf(filepath):
    """Extract raw text from a PDF resume."""
    try:
        from PyPDF2 import PdfReader
    except ImportError:
        raise ImportError("PyPDF2 is required to read PDF files. "
                           "Install it with: pip install PyPDF2")

    text = ""
    reader = PdfReader(filepath)
    for page in reader.pages:
        page_text = page.extract_text()
        if page_text:
            text += page_text + "\n"
    return text


def extract_text_from_txt(filepath):
    """Extract raw text from a .txt resume."""
    with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
        return f.read()


def load_resume_text(filepath):
    """Dispatch based on file extension."""
    if filepath.lower().endswith(".pdf"):
        return extract_text_from_pdf(filepath)
    elif filepath.lower().endswith(".txt"):
        return extract_text_from_txt(filepath)
    else:
        raise ValueError(f"Unsupported file type: {filepath}")


# --------------------------------------------------------------------
# 2. Text Cleaning
# --------------------------------------------------------------------
def clean_text(text):
    """Lowercase, remove special characters/extra whitespace."""
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


# --------------------------------------------------------------------
# 3. Skill Matching
# --------------------------------------------------------------------
def match_skills(resume_text, skill_list):
    """Return matched and missing skills based on simple keyword search."""
    matched, missing = [], []
    for skill in skill_list:
        skill_clean = skill.strip().lower()
        if skill_clean and skill_clean in resume_text:
            matched.append(skill.strip())
        elif skill_clean:
            missing.append(skill.strip())
    return matched, missing


# --------------------------------------------------------------------
# 4. Scoring (TF-IDF + Cosine Similarity)
# --------------------------------------------------------------------
def score_resumes(job_description, resumes_dict):
    """
    resumes_dict: {filename: raw_text}
    Returns a DataFrame ranked by similarity score (0-100).
    """
    filenames = list(resumes_dict.keys())
    documents = [clean_text(job_description)] + [clean_text(t) for t in resumes_dict.values()]

    vectorizer = TfidfVectorizer(stop_words="english")
    tfidf_matrix = vectorizer.fit_transform(documents)

    jd_vector = tfidf_matrix[0:1]
    resume_vectors = tfidf_matrix[1:]

    similarities = cosine_similarity(jd_vector, resume_vectors).flatten()
    scores = (similarities * 100).round(2)

    return pd.DataFrame({
        "Resume": filenames,
        "Match Score (%)": scores
    }).sort_values(by="Match Score (%)", ascending=False).reset_index(drop=True)


# --------------------------------------------------------------------
# 5. Main Pipeline
# --------------------------------------------------------------------
def run_screener(jd_path, resumes_dir, skill_list):
    with open(jd_path, "r", encoding="utf-8", errors="ignore") as f:
        job_description = f.read()

    resumes_dict = {}
    for fname in sorted(os.listdir(resumes_dir)):
        fpath = os.path.join(resumes_dir, fname)
        if os.path.isfile(fpath) and fname.lower().endswith((".txt", ".pdf")):
            resumes_dict[fname] = load_resume_text(fpath)

    if not resumes_dict:
        print("No resumes found in the given directory.")
        return

    ranked_df = score_resumes(job_description, resumes_dict)

    # Attach skill match info
    matched_col, missing_col = [], []
    for fname in ranked_df["Resume"]:
        resume_text_clean = clean_text(resumes_dict[fname])
        matched, missing = match_skills(resume_text_clean, skill_list)
        matched_col.append(", ".join(matched) if matched else "-")
        missing_col.append(", ".join(missing) if missing else "-")

    ranked_df["Matched Skills"] = matched_col
    ranked_df["Missing Skills"] = missing_col

    print("\n===== RESUME SCREENING RESULTS =====\n")
    print(ranked_df.to_string(index=False))

    output_path = os.path.join(os.getcwd(), "screening_results.csv")
    ranked_df.to_csv(output_path, index=False)
    print(f"\nResults saved to: {output_path}")


# --------------------------------------------------------------------
# 6. CLI Entry Point
# --------------------------------------------------------------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="AI-Based Resume Screener")
    parser.add_argument("--jd", required=True, help="Path to job description .txt file")
    parser.add_argument("--resumes", required=True, help="Path to folder containing resumes (.txt/.pdf)")
    parser.add_argument(
        "--skills",
        default="",
        help="Comma-separated list of required skills, e.g. python,sql,aws"
    )
    args = parser.parse_args()

    skill_list = args.skills.split(",") if args.skills else []
    run_screener(args.jd, args.resumes, skill_list)
