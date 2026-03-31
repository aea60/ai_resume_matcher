# AI Resume–Job Matching System

## Project Overview
This project matches resumes to job descriptions using Artificial Intelligence.
It uses Natural Language Processing (NLP) to understand the meaning of text instead
of relying on simple keyword matching.

The system converts text into numbers and compares them using cosine similarity.

---

## How the System Works
1. Resumes and job descriptions are provided as text.
2. Each text is converted into a numerical vector (embedding) using a
   pre-trained SentenceTransformer model.
3. Cosine similarity is calculated between resume vectors and job vectors.
4. Job descriptions are ranked for each resume based on similarity score.
5. The best match is selected and labeled as Excellent, Good, or Weak.

---

## Matching Logic
- Score ≥ 0.75 → Excellent Match
- Score ≥ 0.50 → Good Match
- Score < 0.50 → Weak Match

---

## Technologies Used
- Python
- sentence-transformers
- scikit-learn
- NumPy

---

## How to Run the Project
-Install dependencies:
```bash
pip install sentence-transformers scikit-learn
```
-Run it with this command
```bash
python main.py
```

## Example Output
```bash
Resume 1: Python developer with experience in machine learning and data analysis
  1. Score: 0.83 | Job: Looking for a machine learning engineer with Python experience
  2. Score: 0.46 | Job: Seeking a data scientist experienced in NLP and deep learning
  3. Score: 0.42 | Job: Hiring a backend developer with Java and API development skills
  Best Match → Looking for a machine learning engineer with Python experience (0.83) [Excellent Match]

Resume 2: Software engineer skilled in Java, Spring Boot, and REST APIs
  1. Score: 0.70 | Job: Hiring a backend developer with Java and API development skills
  2. Score: 0.39 | Job: Looking for a machine learning engineer with Python experience
  3. Score: 0.19 | Job: Seeking a data scientist experienced in NLP and deep learning
  Best Match → Hiring a backend developer with Java and API development skills (0.70) [Good Match]

Resume 3: Data scientist with strong background in Python, NLP, and deep learning
  1. Score: 0.79 | Job: Seeking a data scientist experienced in NLP and deep learning
  2. Score: 0.60 | Job: Looking for a machine learning engineer with Python experience
  3. Score: 0.34 | Job: Hiring a backend developer with Java and API development skills
  Best Match → Seeking a data scientist experienced in NLP and deep learning (0.79) [Excellent Match]
```


