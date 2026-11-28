# Blennex RAG Assistant

This version uses the client-safe Blennex Design knowledge base as the topic for the RAG assignment.

## Knowledge files
- 01_Blennex_DNA_Client_Safe.docx
- 02_Blennex_RAG_Quick_Reference.md
- 03_Blennex_FAQ.txt
- 04_Blennex_FAQ.csv
- 05_Blennex_Client_Safe_Knowledge.pdf

## Important
The original supplied document is marked client-safe. Do not add private client credentials, API keys, passwords, financial records, or confidential project data to this RAG dataset.

## Colab
1. Upload `Blennex_RAG_Assignment.zip` to Colab.
2. Extract it under `/content/`.
3. Set:
   `DATA_DIR = Path("/content/Blennex_RAG_Assignment/data")`
4. Run the notebook cells in order:
   Load -> Chunk -> Embed -> ChromaDB -> Retrieval -> Prompt -> Banned words -> Gradio.
5. Do NOT run `drive.mount()` unless you intentionally want to use Google Drive.
6. If you already have the previous project folder, either delete it or use the new path above to avoid mixing datasets.

## Recommended test questions
- What industries does Blennex focus on?
- How does Blennex approach packaging and label design?
- What makes Blennex's 3D visualization different?
- Who is an ideal Blennex client?
- What problems does Blennex solve?
- What does Blennex say about strategy before design?
- What is Blennex's approach to brand identity?
- Ask an unrelated question such as "What is the capital of France?" and verify that the assistant says it does not know based on the documents.

## Hugging Face
Create a Gradio Space. Upload the app code and requirements. Add your LLM API key under Space Settings -> Secrets. Never place the API key in `app.py`.

## Submission
Before submitting, replace `link.txt` with your live Space URL and replace `screenshot.png` with a screenshot of your working deployed app.
