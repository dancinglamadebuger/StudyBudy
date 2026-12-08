
# StudyBudy 2.0

An NLP-powered document and learning assistant
designed to help students study more efficiently.

## Features

- PDF text extraction
- Document-based question answering
- Automatic summarisation
- Interactive quizzes and scoring
- Revision flashcards
- Keyword extraction
- Document explorer
- Source page references

## Technologies Used

- Python
- Streamlit
- PyMuPDF
- Scikit-learn
- Natural Language Processing
- TF-IDF
- Cosine Similarity

## Limitations

- Designed for text-rich English PDF documents.
- Scanned and image-based PDFs without readable text
  are not supported.
- Uses statistical NLP rather than a large language model.
- Automatically generated questions may be imperfect.

## Run Locally

    pip install -r requirements.txt
    python -m streamlit run app.py

## Development

Developed as a student learning project using
AI-assisted coding, implementation and testing.
