import streamlit as st
import google.generativeai as genai
import requests
from bs4 import BeautifulSoup
import chromadb
from typing import List

GOOGLE_API_KEY = " your google api key "
genai.configure(api_key=GOOGLE_API_KEY)
//HARD CODED

class GeminiEmbeddingFunction:
    def __init__(self):
        self.model_name = "models/embedding-001"

    def __call__(self, input: List[str]) -> List[List[float]]:
        embeddings = []
        for text in input:
            response = genai.embed_content(
                model=self.model_name,
                content=text,
                task_type="retrieval_document"
            )
            embeddings.append(response["embedding"])
        return embeddings

embedding_fn = GeminiEmbeddingFunction()
chroma_client = chromadb.Client()

if "rag" in [c.name for c in chroma_client.list_collections()]:
    chroma_client.delete_collection("rag")

collection = chroma_client.create_collection(
    name="rag",
    embedding_function=embedding_fn
)

def scrape_text(url):
    response = requests.get(url)
    soup = BeautifulSoup(response.text, 'html.parser')
    return soup.get_text()

urls = [
    'https://www.”required_website”.io/',
    'https://www.”required_website”.io/app',
    'https://www.”required_website”.io/about-us',
    'https://www.”required_website”.io/pricing'
]

for idx, url in enumerate(urls):
    text = scrape_text(url)
    collection.add(documents=[text], ids=[str(idx)])

st.title("RAG App using LLM ")
query = st.text_input("Ask a question:")

if query:
    results = collection.query(query_texts=[query], n_results=3)
    context = "\n\n".join(results["documents"][0])

    llm = genai.GenerativeModel("gemini-1.5-flash")
    full_prompt = f"""
You are a helpful assistant.

Use the following context to answer the user's question.
If the answer isn't in the context, respond politely and creatively.
End with: "I am very glad to have such a positive response from you."

Context:
{context}

Question: {query}
"""
    response = llm.generate_content(full_prompt)
    st.write(response.text)
