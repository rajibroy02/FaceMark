
from fastapi import FastAPI, UploadFile, File
from fastapi.responses import FileResponse
from fastapi.responses import JSONResponse
import cv2
import numpy as np
import joblib
from insightface.app import FaceAnalysis
from sklearn.neighbors import KNeighborsClassifier
import uvicorn
from fastapi.middleware.cors import CORSMiddleware
from datetime import datetime

# Load saved embeddings from face_embeddings.pkl
embeddings_path = "C:/ATS_VNIT/College Attendance System/face_embeddings.pkl"
X_train, y_train = joblib.load(embeddings_path)

# Ensure all NumPy types are converted to standard Python types
X_train = np.array(X_train, dtype=np.float32)  # Convert embeddings to float32
y_train = np.array(y_train, dtype=str)  # Convert labels to string

# Train KNN classifier
knn = KNeighborsClassifier(n_neighbors=3, metric="cosine")
knn.fit(X_train, y_train)

# Initialize FaceAnalysis (RetinaFace + ArcFace)
face_app = FaceAnalysis(name="buffalo_l", providers=["CPUExecutionProvider"])
face_app.prepare(ctx_id=0)

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def read_image(file):
    image_bytes = file.read()
    image_np = np.frombuffer(image_bytes, np.uint8)
    image = cv2.imdecode(image_np, cv2.IMREAD_COLOR)
    return image


def recognize_faces(image):
    faces = face_app.get(image)
    recognized_faces = set()

    for face in faces:
        bbox = face.bbox.astype(int).tolist()  # Convert bbox to list of ints
        x1, y1, x2, y2 = bbox

        # Extract ArcFace embedding and convert to list
        embedding = face.normed_embedding.reshape(1, -1).astype(np.float32).tolist()  # Ensure JSON serialization

        # Predict label (student name)
        predicted_label = knn.predict(embedding)[0]

        # Ensure JSON serializability
        # recognized_faces.append({"name": str(predicted_label), "bbox": [int(x1), int(y1), int(x2), int(y2)]})
        recognized_faces.add(str(predicted_label))

    return list(recognized_faces)


@app.post("/recognize")
async def recognize(file: UploadFile = File(...)):
    image = read_image(file.file)
    recognized_faces = recognize_faces(image)[0]
    # print(type(recognized_faces))
    # print(recognized_faces)
    return JSONResponse(content={"recognized_faces": recognized_faces, "timestamp": str(datetime.now())})


@app.get("/")
async def serve_index():
    return FileResponse("index.html")


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000)


