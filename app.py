import streamlit as st
import pdfplumber
import docx
import os
import re
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import pandas as pd
from collections import Counter

# --- 1. CONFIGURATION & SETUP ---
st.set_page_config(page_title="AI Resume Screener", layout="wide")
st.title("🤖 AI-Based Resume Screening System")

# Load the Embedding Model (Runs once)
@st.cache_resource
def load_model():
    return SentenceTransformer('all-MiniLM-L6-v2')

model = load_model()

# --- 2. TEXT EXTRACTION FUNCTIONS ---
def extract_text_from_pdf(file):
    text = ""
    with pdfplumber.open(file) as pdf:
        for page in pdf.pages:
            text += page.extract_text() + "\n"
    return text

def extract_text_from_docx(file):
    doc = docx.Document(file)
    text = ""
    for para in doc.paragraphs:
        text += para.text + "\n"
    return text

def extract_text(file):
    file_ext = os.path.splitext(file.name)[1].lower()
    if file_ext == '.pdf':
        return extract_text_from_pdf(file)
    elif file_ext == '.docx':
        return extract_text_from_docx(file)
    else:
        return "Unsupported file format."

# --- 3. PREPROCESSING & KEYWORD EXTRACTION ---
def clean_text(text):
    # Remove special characters but keep alphanumeric and spaces
    text = re.sub(r'[^a-zA-Z0-9\s]', ' ', text)
    text = text.lower()
    return text

def extract_keywords(text, top_n=10):
    # Simple frequency-based keyword extraction
    words = re.findall(r'\b[a-zA-Z]{4,}\b', text) # Words longer than 3 chars
    word_counts = Counter(words)
    return [word for word, count in word_counts.most_common(top_n)]

# --- 4. MAIN LOGIC ---
def run_screening(job_desc_text, resume_files):
    if not job_desc_text:
        return None, None

    # Preprocess Job Description
    clean_jd = clean_text(job_desc_text)
    
    # Generate Job Embedding
    job_embedding = model.encode([clean_jd])
    
    # Extract JD Keywords for Explanation
    jd_keywords = set(extract_keywords(clean_jd, top_n=20))

    results = []

    for file in resume_files:
        # 1. Extract Text
        raw_text = extract_text(file)
        if "Unsupported" in raw_text:
            continue
            
        # 2. Preprocess
        clean_resume = clean_text(raw_text)
        
        # 3. Generate Resume Embedding
        resume_embedding = model.encode([clean_resume])
        
        # 4. Calculate Similarity
        similarity = cosine_similarity(job_embedding, resume_embedding)[0][0]
        
        # 5. Generate Insights (Keyword Overlap)
        resume_keywords = set(extract_keywords(clean_resume, top_n=20))
        matched_skills = jd_keywords.intersection(resume_keywords)
        
        results.append({
            "filename": file.name,
            "score": round(similarity * 100, 2),
            "matched_skills": list(matched_skills),
            "text_preview": raw_text[:200] + "..."
        })

    # Sort by Score
    df_results = pd.DataFrame(results)
    if not df_results.empty:
        df_results = df_results.sort_values(by="score", ascending=False)
    
    return df_results, jd_keywords

# --- 5. UI LAYOUT ---
col1, col2 = st.columns([1, 2])

with col1:
    st.header("1. Job Description")
    jd_input = st.text_area("Paste Job Description here", height=200, placeholder="Enter role, responsibilities, and requirements...")
    
    st.header("2. Upload Resumes")
    uploaded_files = st.file_uploader("Upload Resumes (PDF/DOCX)", accept_multiple_files=True, type=['pdf', 'docx'])

with col2:
    st.header("3. Screening Results")
    
    if st.button("🚀 Screen Candidates"):
        if not jd_input or not uploaded_files:
            st.warning("Please provide a Job Description and at least one Resume.")
        else:
            with st.spinner("AI is analyzing resumes..."):
                df, jd_keywords = run_screening(jd_input, uploaded_files)
                
                if df is not None and not df.empty:
                    st.success(f"Processed {len(df)} resumes.")
                    
                    # Display Top Candidate
                    top_candidate = df.iloc[0]
                    st.subheader(f"🏆 Top Match: {top_candidate['filename']}")
                    st.metric(label="Match Score", value=f"{top_candidate['score']}%")
                    
                    # Explainable Insights
                    st.markdown("### 🔍 Why this candidate?")
                    if top_candidate['matched_skills']:
                        st.write(f"**Matching Skills:** {', '.join(top_candidate['matched_skills'])}")
                    else:
                        st.write("No specific keywords matched, but semantic meaning is high.")
                    
                    st.divider()
                    
                    # Full Table
                    st.dataframe(df[['filename', 'score', 'matched_skills']], use_container_width=True)
                    
                    # Download CSV
                    csv = df.to_csv(index=False).encode('utf-8')
                    st.download_button("Download Results CSV", csv, "screening_results.csv", "text/csv")
                else:
                    st.error("No valid resumes found.")