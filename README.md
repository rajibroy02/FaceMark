# Face Recognition App

This project implements a **Face Recognition system** using the **ArcFace** deep learning model to generate highly discriminative facial embeddings.

## How It Works
1. **Face Detection** – The system detects faces in an image using a pre-trained detector.
2. **Embedding Generation** – Each detected face is passed through the **ArcFace** model, which outputs a fixed-length embedding vector representing the face’s unique features.
3. **Matching & Verification** – These embeddings are compared against stored embeddings using similarity metrics (e.g., cosine similarity) to verify identities or recognize individuals.

The generated embeddings are stored in a serialized `.pkl` file for quick retrieval and matching, allowing efficient performance for both real-time recognition and batch processing.

## Project Structure
```plaintext
face-recognition-app/
├─ app.py                 # Backend application code
├─ index.html             # Frontend interface
├─ requirements.txt       # Python dependencies
├─ data/
│  └─ face_embeddings.pkl # Stored facial embeddings
└─ README.md

## Installation 
git clone https://github.com/<your-username>/face-recognition-app.git
cd FaceMark

# Windows
python -m venv .venv
.venv\Scripts\activate

# macOS/Linux
python -m venv .venv
source .venv/bin/activate

pip install -r requirements.txt

python app.py

### open your browser and navigate to :
http://127.0.0.1:5000

