# -------------------------------
# app.py - Mini PubMed Semantic Search Engine with BioBERT + FAISS
# -------------------------------

import streamlit as st
from Bio import Entrez, Medline
from transformers import AutoTokenizer, AutoModel
import torch
import pandas as pd
import joblib
import os
import faiss
import numpy as np

st.title("Mini PubMed Semantic Search Engine")
st.write("Search PubMed articles semantically using BioBERT embeddings.")

# -------------------------------
# Initialize session state
# -------------------------------
if "index_built" not in st.session_state:
    st.session_state.index_built = False

# -------------------------------
# Input parameters
# -------------------------------
Entrez_email = st.text_input("Enter your email for PubMed API:", "your_email@example.com")
query = st.text_input("Base PubMed query:", "cancer immunotherapy")
retmax = st.number_input("Number of articles to fetch:", min_value=10, max_value=1000, value=100)
top_n = st.number_input("Number of top results to show:", min_value=1, max_value=20, value=5)

# -------------------------------
# Fetch & Build Index
# -------------------------------
if st.button("Fetch & Build Index"):
    with st.spinner("Fetching articles from PubMed..."):
        Entrez.email = Entrez_email
        handle = Entrez.esearch(db="pubmed", term=query, retmax=retmax)
        record = Entrez.read(handle)
        ids = record["IdList"]

        handle = Entrez.efetch(db="pubmed", id=ids, rettype="medline", retmode="text")
        records = list(Medline.parse(handle))

        # Filter records with abstracts
        records = [rec for rec in records if rec.get("AB")]
        st.session_state.titles = [rec.get("TI", "") for rec in records]
        st.session_state.abstracts = [rec.get("AB", "") for rec in records]
        st.session_state.pmids = [rec.get("PMID", "") for rec in records]

    st.success(f"Fetched {len(st.session_state.abstracts)} articles with abstracts.")

    # -------------------------------
    # Load BioBERT
    # -------------------------------
    with st.spinner("Loading BioBERT model..."):
        st.session_state.tokenizer = AutoTokenizer.from_pretrained("dmis-lab/biobert-base-cased-v1.1")
        st.session_state.model = AutoModel.from_pretrained("dmis-lab/biobert-base-cased-v1.1")
    st.success("BioBERT model loaded.")

    # -------------------------------
    # Function to compute embeddings
    # -------------------------------
    def get_embedding(text):
        inputs = st.session_state.tokenizer(text, return_tensors="pt", truncation=True, padding=True, max_length=512)
        with torch.no_grad():
            outputs = st.session_state.model(**inputs)
        return outputs.last_hidden_state[:,0,:].squeeze().numpy()  # CLS token

    # -------------------------------
    # Precompute embeddings with caching
    # -------------------------------
    cache_file = f"pubmed_embeddings_{query.replace(' ', '_')}_{retmax}.pkl"
    if os.path.exists(cache_file):
        st.session_state.article_embeddings = joblib.load(cache_file)
        st.success("Loaded cached embeddings.")
    else:
        with st.spinner("Computing embeddings... This may take a few minutes."):
            st.session_state.article_embeddings = [get_embedding(t + " " + a)
                                                    for t, a in zip(st.session_state.titles, st.session_state.abstracts)]
            joblib.dump(st.session_state.article_embeddings, cache_file)
        st.success(f"Embeddings cached to {cache_file}.")

    # -------------------------------
    # Build FAISS index
    # -------------------------------
    embeddings_matrix = np.array(st.session_state.article_embeddings).astype('float32')
    faiss.normalize_L2(embeddings_matrix)
    dim = embeddings_matrix.shape[1]
    st.session_state.index = faiss.IndexFlatIP(dim)
    st.session_state.index.add(embeddings_matrix)
    st.session_state.index_built = True
    st.success(f"FAISS index built with {st.session_state.index.ntotal} vectors.")

# -------------------------------
# Query input and search
# -------------------------------
query_text = st.text_area("Enter your query abstract/text:")

if st.button("Search"):
    if not st.session_state.index_built:
        st.warning("Please fetch and build the index first!")
    elif not query_text.strip():
        st.warning("Please enter a query abstract/text.")
    else:
        # Compute query embedding
        inputs = st.session_state.tokenizer(query_text, return_tensors="pt", truncation=True, padding=True, max_length=512)
        with torch.no_grad():
            outputs = st.session_state.model(**inputs)
        query_emb = outputs.last_hidden_state[:,0,:].squeeze().numpy().astype('float32')
        faiss.normalize_L2(query_emb.reshape(1, -1))

        # Search top N
        distances, indices = st.session_state.index.search(query_emb.reshape(1, -1), top_n)
        top_indices = indices[0]
        top_scores = distances[0]

        # Prepare DataFrame
        df_top = pd.DataFrame({
            "PMID": [st.session_state.pmids[i] for i in top_indices],
            "Title": [st.session_state.titles[i] for i in top_indices],
            "Cosine_Similarity": top_scores
        })

        st.subheader(f"Top {top_n} Most Semantically Similar Articles:")
        st.dataframe(df_top.reset_index(drop=True))
