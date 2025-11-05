# ================================================
# SMART PRESENCE - 100% WORKING (NO DOWNLOADS!)
# Submitted by: Hussain Warraich + Team
# ================================================

from flask import Flask, render_template, request, redirect, url_for, flash
import cv2
import numpy as np
import mysql.connector
import pickle
import os

app = Flask(__name__)
app.secret_key = 'smart_presence_2025'

# === MySQL CONFIG ===
DB_CONFIG = {
    'host': 'localhost',
    'user': 'root',
    'password': 'password',  # Change if your MySQL password is different
    'database': 'smart_presence'
}

try:
    db = mysql.connector.connect(**DB_CONFIG)
    cursor = db.cursor()
    print("MySQL Connected!")
except Exception as e:
    print("MySQL Error:", e)

# Create tables
cursor.execute("""
CREATE TABLE IF NOT EXISTS users (
    id INT AUTO_INCREMENT PRIMARY KEY,
    name VARCHAR(100),
    encoding BLOB
)
""")
cursor.execute("""
CREATE TABLE IF NOT EXISTS attendance (
    id INT AUTO_INCREMENT PRIMARY KEY,
    name VARCHAR(100),
    timestamp DATETIME DEFAULT CURRENT_TIMESTAMP
)
""")
db.commit()

# Load known faces
ENCODINGS_FILE = 'known_faces.pickle'
if os.path.exists(ENCODINGS_FILE):
    with open(ENCODINGS_FILE, 'rb') as f:
        known_data = pickle.load(f)
    known_descriptors = known_data["descriptors"]
    known_names = known_data["names"]
else:
    known_descriptors = []
    known_names = []

# Use built-in Haar Cascade
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

# ORB + FLANN
orb = cv2.ORB_create(nfeatures=500)
flann = cv2.FlannBasedMatcher(
    dict(algorithm=6, table_number=6, key_size=12, multi_probe_level=1),
    dict(checks=50)
)

@app.route('/')
@app.route('/main_page')
def main_page():
    return render_template('main_page.html')

@app.route('/upload_img', methods=['GET', 'POST'])
def upload_img():
    if request.method == 'POST':
        name = request.form['name']
        file = request.files['file']
        img_data = file.read()
        nparr = np.frombuffer(img_data, np.uint8)
        image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        faces = face_cascade.detectMultiScale(gray, 1.3, 5)
        if len(faces) == 0:
            flash("No face detected! Use clear front photo.")
            return redirect(url_for('upload_img'))
        
        (x, y, w, h) = faces[0]
        face_roi = gray[y:y+h, x:x+w]
        
        kp, des = orb.detectAndCompute(face_roi, None)
        if des is None:
            flash("No features! Try better lighting.")
            return redirect(url_for('upload_img'))
        
        known_descriptors.append(des)
        known_names.append(name)
        with open(ENCODINGS_FILE, 'wb') as f:
            pickle.dump({"descriptors": known_descriptors, "names": known_names}, f)
        
        cursor.execute("INSERT INTO users (name, encoding) VALUES (%s, %s)", (name, pickle.dumps(des)))
        db.commit()
        flash(f"{name} registered successfully!")
        return redirect(url_for('main_page'))
    
    return render_template('upload_img.html')

@app.route('/detected')
def detected():
    return render_template('detected.html')

@app.route('/detected_stream')
def detected_stream():
    def generate():
        cap = cv2.VideoCapture(0)
        recognized_today = set()
        
        while True:
            ret, frame = cap.read()
            if not ret: break
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = face_cascade.detectMultiScale(gray, 1.3, 5)
            
            for (x, y, w, h) in faces:
                face_roi = gray[y:y+h, x:x+w]
                kp2, des2 = orb.detectAndCompute(face_roi, None)
                if des2 is None: continue
                
                name = "Unknown"
                best_matches = 0
                for i, known_des in enumerate(known_descriptors):
                    matches = flann.knnMatch(known_des, des2, k=2)
                    good = [m for m, n in matches if m.distance < 0.7 * n.distance]
                    if len(good) > best_matches and len(good) > 10:
                        best_matches = len(good)
                        name = known_names[i]
                
                if name != "Unknown" and name not in recognized_today:
                    cursor.execute("INSERT INTO attendance (name) VALUES (%s)", (name,))
                    db.commit()
                    recognized_today.add(name)
                
                cv2.rectangle(frame, (x, y), (x+w, y+h), (0,255,0), 2)
                cv2.putText(frame, name, (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,0), 2)
            
            ret, jpeg = cv2.imencode('.jpg', frame)
            yield (b'--frame\r\nContent-Type: image/jpeg\r\n\r\n' + jpeg.tobytes() + b'\r\n')
        
        cap.release()
    
    return app.response_class(generate(), mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/add2db')
def add2db():
    cursor.execute("SELECT name, timestamp FROM attendance ORDER BY timestamp DESC")
    records = cursor.fetchall()
    return render_template('add2db.html', records=records)

if __name__ == '__main__':
    print("Smart Presence Started!")
    app.run(host='127.0.0.1', port=5000, debug=True)