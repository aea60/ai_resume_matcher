from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np
import os
from PyPDF2 import PdfReader

def load_resumes_from_pdfs(folder_path):
    texts = []

    for file_name in os.listdir(folder_path):
        if file_name.lower().endswith(".pdf"):
            full_path = os.path.join(folder_path, file_name)
            reader = PdfReader(full_path)

            text = ""
            for page in reader.pages:
                text += page.extract_text() + " "

            texts.append(text.strip())

    return texts


BASE_DIR = os.path.dirname(os.path.abspath(__file__))

def load_text_file(path):
    with open(path, "r", encoding="utf-8") as f:
        return [line.strip() for line in f if line.strip()]


resumes = load_resumes_from_pdfs(
    os.path.join(BASE_DIR, "data", "resumes")
)

jobs = load_text_file(os.path.join(BASE_DIR, "data", "jobs.txt"))


# Load model
model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

# Create embeddings
resume_embeddings = model.encode(resumes)
job_embeddings = model.encode(jobs)

# Compute similarity matrix
similarity_matrix = cosine_similarity(resume_embeddings, job_embeddings)

# Rank jobs for each resume
for i, resume in enumerate(resumes):
    print(f"\nResume {i+1}: {resume}")

    scores = similarity_matrix[i]
    job_scores = list(zip(jobs, scores))
    job_scores.sort(key=lambda x: x[1], reverse=True)

    for rank, (job, score) in enumerate(job_scores, start=1):
        print(f"  {rank}. Score: {score:.2f} | Job: {job}")

    # Job match
    best_job, best_score = job_scores[0]

    if best_score >= 0.75:
        level = "Excellent Match"
    elif best_score >= 0.60:
        level = "Good Match"
    else:
        level = "Weak Match"

    print(f"Best Match → {best_job} ({best_score:.2f}) [{level}]")

