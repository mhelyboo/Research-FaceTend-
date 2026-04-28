import os
import cv2
import pickle
import numpy as np
import pytz
import asyncio
import time

from pymongo import MongoClient
from ultralytics import YOLO
from keras_facenet import FaceNet
from concurrent.futures import ThreadPoolExecutor
from fastapi import FastAPI, Depends, Request, Form, UploadFile, File, HTTPException
from fastapi.responses import FileResponse, HTMLResponse, StreamingResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from database import get_db
from pathlib import Path
from datetime import datetime, timezone, timedelta


PH_TZ = pytz.timezone("Asia/Manila")

app = FastAPI(title="FaceTend")
app.mount("/static", StaticFiles(directory="static"), name="static")

MEDIA_DIR = Path("media/faces")
MEDIA_DIR.mkdir(parents=True, exist_ok=True)


yolo_model = YOLO(r"C:\Users\mhelr\AppData\Local\Programs\Python\Python311\FaceTend\best_faces.pt")
facenet = FaceNet()
camera = cv2.VideoCapture(1, cv2.CAP_DSHOW)


client = MongoClient("mongodb://localhost:27017/")
db = client["FaceTend"]
students = db["students"] 

executor = ThreadPoolExecutor(max_workers=2)

def read_frames():
    success, frame = camera.read()
    if not success:
        return None
    return frame

def get_face_embedding(img_bgr: np.ndarray) -> np.ndarray:
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    embeddings = facenet.embeddings([img_rgb])
    return embeddings[0]

def l2_distance(emb1, emb2):
    return np.linalg.norm(emb1 - emb2)

candidates_cache = []
last_update_cache = 0
cache_duration = 30

def get_candidates():
    global candidates_cache, last_update_cache
    now = time.time()
    if now - last_update_cache > cache_duration:
        candidates_cache = list(db.students.find({"embedding": {"$ne": None}}))
        last_update_cache = now
    return candidates_cache


def process_frame_blocking(frame, candidates, save_unknown=True, thresh=0.6):
    if frame is None:
        print("❌ ERROR: Frame is None!")
        return frame, [], []
    
    print(f"✅ Frame captured: {frame.shape}")
    
    results = yolo_model(frame, conf=0.05)
    r = results[0]
    print(f"🔍 Boxes detected: {len(r.boxes)}")

    annotated = frame.copy()
    detections = []
    unknown_faces = []



    for idx, box in enumerate(r.boxes.xyxy):
        x1, y1, x2, y2 = map(int, box.cpu().numpy())
        cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 255, 0), 2)
            
        face = frame[y1:y2, x1:x2]
        if face.size == 0:
            continue
        
        embedding = get_face_embedding(face)

        best_name = "Unknown"
        best_id = None
        best_dist = 10.0
        

        for student in candidates:
            embeddings_list = student.get("embedding", [])

            if isinstance(embeddings_list[0], list):
                for ref in embeddings_list:
                    ref = np.array(ref, dtype=np.float32)
                    dist = l2_distance(embedding, ref)
                    if dist < best_dist:
                        best_dist = dist
                        best_name = student.get("name", "Unknown")
                        best_id = student["student_id"]
            else:
                ref = np.array(embeddings_list, dtype=np.float32)
                dist = l2_distance(embedding, ref)
                if dist < best_dist:
                    best_dist = dist
                    best_name = student.get("name", "Unknown")
                    best_id = student["student_id"]


        is_known = best_dist <= thresh and best_id is not None

        if is_known:
            label = f"{best_name} ({best_dist:.2f})"
            color = (255, 0, 0) 
    
            detections.append({
                "student_id": best_id,
                "name": best_name,
                "distance": float(best_dist)
             })
        else:
            label = f"Unknown ({best_dist:.2f})"
            color = (0, 255, 0)
    
            if save_unknown:
                unknown_faces.append({
                    "face_image": face.copy(),
                    "bbox": (x1, y1, x2, y2),
                    "distance": float(best_dist),
                    "closest_id": best_id,
                    "index": idx
                })

        cv2.putText(annotated, label, (x1, y1 - 10), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
    
    return annotated, detections, unknown_faces

async def gen_yolo_frames():
                COOLDOWN_MINUTES = 30
                UNKNOWN_FACES_DIR = Path("media/unknown_faces")
                UNKNOWN_FACES_DIR.mkdir(parents=True, exist_ok=True)
                last_unknown_save = {}
                UNKNOWN_SAVE_INTERVAL = 5

                while True:
                    loop = asyncio.get_event_loop()
                    frame = await loop.run_in_executor(executor, read_frames)

                    if frame is None:
                        await asyncio.sleep(0.1)
                        continue

                    candidates = get_candidates()

                    annotated, detections, unknown_faces = await loop.run_in_executor(
                        executor, 
                        process_frame_blocking, 
                        frame, 
                        candidates,
                        True
                    )

                    now_utc = datetime.now(timezone.utc)
                    current_time = time.time()
                    for det in detections:
                        student_id = det["student_id"]


                        last_log = db.attendance.find_one(
                            {"student_id": student_id},
                            sort=[("timestamp", -1)],
                        )
                
                        if last_log:
                           last_time = last_log["timestamp"]
                           if last_time.tzinfo is None:
                                 last_time = last_time.replace(tzinfo=timezone.utc)
                           if (now_utc - last_time) < timedelta(minutes=COOLDOWN_MINUTES):
                                continue

                        new_status = "in" if not last_log or last_log.get("status") == "out" else "out"

                        db.attendance.insert_one({
                            "student_id": student_id,
                            "name": det["name"],
                            "timestamp": now_utc,
                            "distance": float(det["distance"]),
                            "status": new_status
                        })

                        print(f"Logged {det['name']} as {new_status} at {now_utc.isoformat()}")

                    for unknown in unknown_faces:
                        pos_hash = f"{unknown['bbox'][0]//50}_{unknown['bbox'][1]//50}"

                        if pos_hash in last_unknown_save:
                            if current_time - last_unknown_save[pos_hash] < UNKNOWN_SAVE_INTERVAL:
                                continue

                        now_utc = datetime.now(timezone.utc)   
                        timestamp_str = now_utc.strftime("%Y%m%d_%H%M%S_%f")[:-3]
                        filename = f"unknown_{timestamp_str}_d{unknown['distance']:.2f}.jpg"
                        filepath = UNKNOWN_FACES_DIR / filename

                        cv2.imwrite(str(filepath), unknown["face_image"])  

                        db.unknown_faces.insert_one({
                             "filename": filename,
                             "filepath": str(filepath),
                             "timestamp": now_utc, 
                             "distance": float(unknown["distance"]),
                             "closest_id": unknown["closest_id"],
                             "bbox": {
                                  "x1": int(unknown["bbox"][0]),
                                  "y1": int(unknown["bbox"][1]),
                                  "x2": int(unknown["bbox"][2]),
                                  "y2": int(unknown["bbox"][3])
                             },
                             "reviewed": False
                        })         
                        last_unknown_save[pos_hash] = current_time
                        print(f"Saved unknown face to {filepath} with distance {unknown['distance']:.2f}")

                    ok, buffer = cv2.imencode(".jpg", annotated)
                    if ok:
                        yield (
                            b"--frame\r\n"
                            b"Content-Type: image/jpeg\r\n\r\n" + buffer.tobytes() + b"\r\n"
                        )
                    
                    await asyncio.sleep(0.03)

@app.get("/video-stream")
async def video_stream():
    return StreamingResponse(
        gen_yolo_frames(),   
        media_type="multipart/x-mixed-replace; boundary=frame",
    )

@app.post("/recognize-face")
async def recognize_face(
    file: UploadFile = File(...),
    db=Depends(get_db),
):
    data = await file.read()
    nparr = np.frombuffer(data, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

    if img is None:
        raise HTTPException(status_code=400, detail="Could not read image.")

    cv2.imwrite("debug_recognize.jpg", img)

    results = yolo_model(img, conf=0.1)
    r = results[0]
    print("recognize boxes:", len(r.boxes))

    if len(r.boxes) == 0:
        raise HTTPException(status_code=400, detail="No object detected.")

    candidates = list(db.students.find({"embedding": {"$ne": None}}))

    recognized = []
    now_utc = datetime.now(timezone.utc)

    THRESH = 0.6
    COOLDOWN_MINUTES = 10

    for box in r.boxes.xyxy:
        x1, y1, x2, y2 = map(int, box.cpu().numpy())
        crop = img[y1:y2, x1:x2]
        if crop.size == 0:
            continue

        emb = get_face_embedding(crop)

        best_id = None
        best_name = None
        best_dist = 10.0

        for s in candidates:
            embedding_list = s.get("embedding", [])

            if isinstance(embedding_list[0], list):
                for rem_emb_list in embedding_list:
                    ref_emb = np.array(rem_emb_list, dtype=np.float32)
                    d = l2_distance(emb, ref_emb)
                    if d < best_dist:
                        best_dist = d
                        best_id = s["student_id"]
                        best_name = s["name"]
            else:    
                ref_emb = np.array(s["embedding"], dtype=np.float32)
                d = l2_distance(emb, ref_emb)
                if d < best_dist:
                    best_dist = d
                    best_id = s["student_id"]
                    best_name = s["name"]

        if best_dist > THRESH or best_id is None:
            
            doc = {
                "student_id": None,
                "name": "Unknown",
                "timestamp": now_utc,
                "status": "unknown",
                "distance": float(best_dist),
                "logout_time": None,
            }
            db.attendance.insert_one(doc)
            recognized.append(
                {
                    "student_id": None,
                    "name": "Unknown",
                    "status": "unknown",
                    "distance": float(best_dist),
                }
            )
            continue

        last_log = db.attendance.find_one(
            {"student_id": best_id},
            sort=[("timestamp", -1)],
        )

        if last_log:
            last_time = last_log["timestamp"]
            if last_time.tzinfo is None:
                last_time = last_time.replace(tzinfo=timezone.utc)
            time_diff = now_utc - last_time
            if time_diff < timedelta(minutes=COOLDOWN_MINUTES):
                continue

        new_status = (
            "in" if not last_log or last_log.get("status") == "out" else "out"
        )

        doc = {
            "student_id": best_id,
            "name": best_name,
            "timestamp": now_utc,
            "status": new_status,
            "distance": float(best_dist),
            "logout_time": None if new_status == "in" else now_utc,
        }
        db.attendance.insert_one(doc)
        recognized.append(
            {
                "student_id": best_id,
                "name": best_name,
                "status": new_status,
                "distance": float(best_dist),
            }
        )

    return recognized


@app.get("/", response_class=HTMLResponse)
async def index():
    return FileResponse("static/index.html")

@app.get("/register", response_class=HTMLResponse)
async def show_register(request: Request):
    return FileResponse("static/register.html")

@app.post("/register-capture")
async def register_capture(
    student_id: str = Form(...),
    name: str = Form(...),
    db=Depends(get_db),
):
    student = db.students.find_one({"student_id": student_id}) or {}
    existing_embedding = student.get("embedding", [])  
    current_count = len(existing_embedding)

    if current_count >= 10:
        return {"message": "Congratulations! You have already registered 10 images. Thank you for Registering!"}
    
    frame = read_frames()
    if frame is None:
        return {"message": "Failed to capture frame."}
    
    results = yolo_model(frame, conf=0.1)
    r = results[0]

    if len(r.boxes) == 0:
        return {"message": "No face detected. Please try again."}
    
    box = r.boxes.xyxy[0]
    x1, y1, x2, y2 = map(int, box.cpu().numpy())

    face_crop = frame[y1:y2, x1:x2]

    if face_crop.size == 0:
        return {"message": "Failed to crop face. Please try again."}
    
    embedding = get_face_embedding(face_crop)

    image_filename = f"{student_id}_{current_count + 1}.jpg"
    cv2.imwrite(str(MEDIA_DIR / image_filename), face_crop)

    db.students.update_one(
        {"student_id": student_id},
        {"$set": {"name": name}, "$push": {"embedding": embedding.tolist()}},
        upsert=True
    )
    global last_update_cache
    last_update_cache = 0


    return {"message": f"Image {current_count + 1} registered for {name}. Please capture more!"}


@app.get("/api/attendance-today")
async def api_attendance_today(db=Depends(get_db)):
    now_utc = datetime.now(timezone.utc)
    start_of_day_utc = datetime(
        now_utc.year, now_utc.month, now_utc.day, tzinfo=timezone.utc
    )

    rows = []
    cursor = (
        db.attendance.find({"timestamp": {"$gte": start_of_day_utc}})
        .sort("timestamp", -1)
    )
    for doc in cursor:
        ts_utc = doc["timestamp"]
        if ts_utc.tzinfo is None:
            ts_utc = ts_utc.replace(tzinfo=timezone.utc)
        ts_ph = ts_utc.astimezone(PH_TZ)

        rows.append({
                "student_id": doc.get("student_id"),
                "name": doc.get("name"),
                "status": doc.get("status"),
                "time_in": ts_ph.strftime("%H:%M:%S"),
            }
        )
    return rows



def compute_metrics(tp, fp, fn, tn):
    total = tp + fp + fn + tn
    accuracy = (tp + tn) / total if total else 0.0
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    if precision + recall:
        f1 = 2 * precision * recall / (precision + recall)
    else:
        f1 = 0.0
    mean_score = (precision + recall + f1) / 3.0
    return accuracy, precision, recall, f1, mean_score


@app.get("/evaluation")
async def evaluation(db=Depends(get_db)):
    metrics_doc = db.metrics.find_one({"name": "model_eval"}) or {}
    tp = metrics_doc.get("tp", 0)
    fp = metrics_doc.get("fp", 0)
    fn = metrics_doc.get("fn", 0)
    tn = metrics_doc.get("tn", 0)

    acc, prec, rec, f1, mean_score = compute_metrics(tp, fp, fn, tn)

    metrics = {
        "accuracy": round(acc * 100, 2),
        "precision": round(prec, 3),
        "recall": round(rec, 3),
        "f1": round(f1, 3),
        "mean_score": round(mean_score, 3),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "total": tp + fp + fn + tn,
        "threshold": metrics_doc.get("threshold", 0.6),
    }

    return metrics

@app.get("/api/index-stats")
async def api_index_stats(db=Depends(get_db)):
    now_utc = datetime.now(timezone.utc)
    start_of_day_utc = datetime(
        now_utc.year, now_utc.month, now_utc.day, tzinfo=timezone.utc
    )

    present_count = db.attendance.count_documents({
        "timestamp": {"$gte": start_of_day_utc},
        "status": "in",
        "logout_time": None,
    })
    total_students = db.students.count_documents({})
    absent_count = max(total_students - present_count, 0)

    stats = {
        "total_students": total_students,
        "present": present_count,
        "absent": absent_count,
    }
    return stats
