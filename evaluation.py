import os
import cv2
import numpy as np
from pymongo import MongoClient
from ultralytics import YOLO
from keras_facenet import FaceNet

# 1. Initialize Models and Database
print("Loading models...")
yolo_model = YOLO(r"C:\Users\mhelr\AppData\Local\Programs\Python\Python311\FaceTend\best_faces.pt")
facenet = FaceNet()

client = MongoClient("mongodb://localhost:27017/")
db = client["FaceTend"]
candidates = list(db.students.find({"embedding": {"$ne": None}}))

# 2. Setup Variables
TEST_DIR = "media/faces"
THRESH = 0.6

# Metrics counters
TP = 0
FP = 0
FN = 0
TN = 0

def get_face_embedding(img_bgr):
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    embeddings = facenet.embeddings([img_rgb])
    return embeddings[0]

def l2_distance(emb1, emb2):
    return np.linalg.norm(emb1 - emb2)

print("Starting evaluation...")

# 3. Loop through every folder in the test dataset
for folder_name in os.listdir(TEST_DIR):
    folder_path = os.path.join(TEST_DIR, folder_name)
    
    # Skip if it's not a directory
    if not os.path.isdir(folder_path):
        continue
        
    ground_truth_id = folder_name # The folder name is our correct answer!

    # Loop through every image in this folder
    for filename in os.listdir(folder_path):
        if not filename.lower().endswith(('.png', '.jpg', '.jpeg')):
            continue
            
        img_path = os.path.join(folder_path, filename)
        img = cv2.imread(img_path)
        
        if img is None:
            continue

        # Run YOLO to find the face
        results = yolo_model(img, conf=0.3)
        r = results[0]
        
        # If YOLO doesn't find a face at all
        if len(r.boxes) == 0:
            if ground_truth_id == "unknown":
                TN += 1 # Correctly ignored an unknown person
            else:
                FN += 1 # Failed to detect a registered student
            continue

        # Assume we are testing images with only ONE clear face for evaluation
        box = r.boxes.xyxy[0] 
        x1, y1, x2, y2 = map(int, box.cpu().numpy())
        face_crop = img[y1:y2, x1:x2]
        
        if face_crop.size == 0:
            continue

        # Get FaceNet embedding
        emb = get_face_embedding(face_crop)
        
        best_id = None
        best_dist = 1e9

        # Compare against Database
        for s in candidates:
            ref_emb = np.array(s["embedding"], dtype=np.float32)
            dist = l2_distance(emb, ref_emb)
            if dist < best_dist:
                best_dist = dist
                best_id = s["student_id"]

        # Make the Final Prediction
        if best_dist > THRESH or best_id is None:
            predicted_id = "unknown"
        else:
            predicted_id = best_id

        # 4. Compare Prediction vs Ground Truth (The Rubric)
        if ground_truth_id == "unknown":
            if predicted_id == "unknown":
                TN += 1 # Correctly identified as stranger
            else:
                FP += 1 # Falsely identified stranger as a student
        else:
            # The person is a registered student
            if predicted_id == ground_truth_id:
                TP += 1 # Correctly identified the specific student
            elif predicted_id == "unknown":
                FN += 1 # Failed to recognize the student
            else:
                FP += 1 # Recognized them as the WRONG student

# 5. Save Results to Database for FastAPI to read!
print("\nEvaluation Complete!")
print(f"TP: {TP}, FP: {FP}, FN: {FN}, TN: {TN}")

# Update or insert into the metrics collection
db.metrics.update_one(
    {"name": "model_eval"},
    {"$set": {
        "tp": TP,
        "fp": FP,
        "fn": FN,
        "tn": TN,
        "threshold": THRESH
    }},
    upsert=True
)

print("Metrics saved to MongoDB! You can now check your /evaluation endpoint.")