# AI-Based Resume Screener

A simple Python project that screens and ranks resumes against a job
description using **TF-IDF vectorization** + **Cosine Similarity**,
and highlights matched/missing skills.

## How It Works
1. Reads the job description (`.txt`) and all resumes (`.txt` / `.pdf`) from a folder.
2. Cleans and vectorizes the text using `TfidfVectorizer`.
3. Computes a **match score (0–100%)** between each resume and the job
   description using cosine similarity.
4. Checks each resume against a list of required skills you provide,
   reporting **matched** and **missing** skills.
5. Prints a ranked table and saves results to `screening_results.csv`.

## Setup
```bash
pip install -r requirements.txt
```

## Usage
```bash
python main.py --jd sample_data/job_description.txt \
                --resumes sample_data/resumes \
                --skills "python,sql,aws,machine learning,communication"
```

- `--jd`      : path to the job description text file
- `--resumes` : path to a folder containing resume files (.txt or .pdf)
- `--skills`  : comma-separated list of required skills to check for (optional)

## Sample Output
```
     Resume  Match Score (%)                                    Matched Skills                                    Missing Skills
resume1.txt            50.04 python, sql, aws, machine learning, communication                                                 -
resume2.txt            14.08                             python, communication                        sql, aws, machine learning
resume3.txt             7.14                                                 -            python, sql, aws, machine learning, communication
```

## Project Structure
```
resume_screener/
│── main.py
│── requirements.txt
│── README.md
└── sample_data/
    ├── job_description.txt
    └── resumes/
        ├── resume1.txt
        ├── resume2.txt
        └── resume3.txt
```

## Ideas to Extend
- Use spaCy/NLTK for proper NLP entity extraction (names, education, experience years).
- Add a Streamlit/Flask UI for drag-and-drop resume upload.
- Use sentence embeddings (e.g. `sentence-transformers`) instead of TF-IDF for
  more semantically aware matching.
- Add support for `.docx` resumes.
- Weight skill matches into the overall score (not just semantic similarity).
