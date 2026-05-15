from flask import Flask, render_template, request
import os
import requests

from dotenv import load_dotenv
from pypdf import PdfReader

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma

# Load environment variables
load_dotenv()

app = Flask(__name__)

UPLOAD_FOLDER = "uploads"
DB_FOLDER = "database"

app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER

# HuggingFace Embedding Model
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# Home Page
@app.route("/")
def home():
    return render_template("index.html")


# Upload PDF Route
@app.route("/upload", methods=["POST"])
def upload_pdf():

    if "pdf_file" not in request.files:
        return "No file uploaded"

    file = request.files["pdf_file"]

    if file.filename == "":
        return "No selected file"

    # Save uploaded PDF
    filepath = os.path.join(app.config["UPLOAD_FOLDER"], file.filename)
    file.save(filepath)

    # Read PDF
    reader = PdfReader(filepath)

    extracted_text = ""

    for page in reader.pages:
        text = page.extract_text()

        if text:
            extracted_text += text

    # Check empty text
    if extracted_text.strip() == "":
        return "No readable text found in PDF"

    # Split text into chunks
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )

    text_chunks = text_splitter.split_text(extracted_text)

    # Store embeddings in ChromaDB
    Chroma.from_texts(
        text_chunks,
        embedding=embeddings,
        persist_directory=DB_FOLDER
    )

    return """
    <!DOCTYPE html>
    <html>
    <head>

    <style>

    body{
        font-family: Arial, sans-serif;
        background:#f5f7fb;
        display:flex;
        justify-content:center;
        align-items:center;
        height:100vh;
    }

    .box{
        background:white;
        padding:40px;
        border-radius:20px;
        box-shadow:0 10px 30px rgba(0,0,0,0.08);
        text-align:center;
    }

    h1{
        color:#16a34a;
        margin-bottom:20px;
    }

    a{
        display:inline-block;
        margin-top:20px;
        padding:12px 20px;
        background:#111827;
        color:white;
        text-decoration:none;
        border-radius:10px;
    }

    </style>

    </head>

    <body>

    <div class="box">

        <h1>PDF Uploaded Successfully</h1>

        <p>Your PDF has been processed and stored successfully.</p>

        <a href="/">Go Back</a>

    </div>

    </body>
    </html>
    """


# Ask Question Route
@app.route("/ask", methods=["POST"])
def ask_question():

    question = request.form["question"]

    # Load vector database
    vector_store = Chroma(
        persist_directory=DB_FOLDER,
        embedding_function=embeddings
    )

    # Search similar chunks
    docs = vector_store.similarity_search(question, k=3)

    # Combine context
    context = "\n".join([doc.page_content for doc in docs])

    # Prompt
    prompt = f"""
Answer the question based only on the context below.

Context:
{context}

Question:
{question}
"""

    # OpenRouter API Request
    headers = {
        "Authorization": f"Bearer {os.getenv('OPENROUTER_API_KEY')}",
        "Content-Type": "application/json"
    }

    data = {
        "model": "openai/gpt-3.5-turbo",
        "messages": [
            {
                "role": "user",
                "content": prompt
            }
        ]
    }

    response = requests.post(
        "https://openrouter.ai/api/v1/chat/completions",
        headers=headers,
        json=data
    )

    result = response.json()

    print(result)

    # Handle API response safely
    if "choices" in result:
        answer = result["choices"][0]["message"]["content"]
    else:
        answer = result.get("error", {}).get("message", "Unknown API Error")

    return f"""
<!DOCTYPE html>
<html>

<head>

<style>

*{{
    margin:0;
    padding:0;
    box-sizing:border-box;
    font-family: Arial, sans-serif;
}}

body{{
    background:#f5f7fb;
    min-height:100vh;
    padding:40px;
}}

.container{{
    max-width:900px;
    margin:auto;
    background:white;
    border-radius:20px;
    padding:35px;
    box-shadow:0 10px 30px rgba(0,0,0,0.08);
}}

h1{{
    text-align:center;
    margin-bottom:30px;
    color:#111827;
}}

.box{{
    padding:25px;
    border-radius:15px;
    margin-bottom:25px;
}}

.question{{
    background:#dbeafe;
    border-left:6px solid #2563eb;
}}

.answer{{
    background:#dcfce7;
    border-left:6px solid #16a34a;
}}

.box h2{{
    margin-bottom:15px;
    color:#111827;
}}

.box p{{
    line-height:1.8;
    color:#374151;
    font-size:16px;
}}

.back-btn{{
    display:inline-block;
    padding:12px 20px;
    background:#111827;
    color:white;
    text-decoration:none;
    border-radius:10px;
    transition:0.3s;
}}

.back-btn:hover{{
    background:#1f2937;
}}

</style>

</head>

<body>

<div class="container">

<h1>AI PDF Chatbot</h1>

<div class="box question">
    <h2>Your Question</h2>
    <p>{question}</p>
</div>

<div class="box answer">
    <h2>AI Answer</h2>
    <p>{answer}</p>
</div>

<a class="back-btn" href="/">Ask Another Question</a>

</div>

</body>
</html>
"""


if __name__ == "__main__":
    app.run(debug=True)