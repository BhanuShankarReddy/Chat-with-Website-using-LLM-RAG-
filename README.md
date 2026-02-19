1. Introduction:
   
This mini project demonstrates how to apply Retrieval-Augmented Generation (RAG) to live website content. Using LLM and an in-memory ChromaDB vector store, this app scrapes text from specified web pages, embeds the content using LLM’s embedding model, and allows users to query the content through a Streamlit interface. Answers are generated only based on the retrieved webpage context.

2. Python Requirements:

Ensure the following Python packages are installed:
• streamlit
• google-generativeai
• requests
• beautifulsoup4
• chromadb
