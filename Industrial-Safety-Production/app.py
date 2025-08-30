from flask import Flask, render_template, request, jsonify
import cv2
from ultralytics import YOLO
import numpy as np
import base64
import os
from io import BytesIO
from datetime import datetime

app = Flask(__name__)

# Load the trained model
model_path = "best.pt"
model = YOLO(model_path)

# Simulated historical detection records (in-memory storage for this example)
historical_records = [
    {"date": "2025-08-28", "time": "09:00 CST", "detection": "Phone detected", "confidence": "85%"},
    {"date": "2025-08-28", "time": "09:10 CST", "detection": "No phone", "confidence": "0%"},
    {"date": "2025-08-27", "time": "14:30 CST", "detection": "Phone detected", "confidence": "92%"},
    {"date": "2025-08-27", "time": "15:00 CST", "detection": "No phone", "confidence": "0%"},
]

# Route for the home page
@app.route('/')
def index():
    return render_template('index.html')

# Route for detecting objects in an uploaded image
@app.route('/detect', methods=['POST'])
def detect():
    if 'file' not in request.files:
        return jsonify({'error': 'No file part'}), 400
    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'No selected file'}), 400

    # Read the image
    img = cv2.imdecode(np.frombuffer(file.read(), np.uint8), cv2.IMREAD_COLOR)
    results = model.predict(img)

    # Process detection results
    for result in results:
        boxes = result.boxes.xyxy.cpu().numpy()
        confidences = result.boxes.conf.cpu().numpy()
        classes = result.boxes.cls.cpu().numpy()
        for box, conf, cls in zip(boxes, confidences, classes):
            if cls == 0 and conf > 0.5:  # Class 0 is 'phone' with confidence > 0.5
                x1, y1, x2, y2 = map(int, box)
                cv2.rectangle(img, (x1, y1), (x2, y2), (0, 0, 255), 2)
                cv2.putText(img, f'Phone: {conf:.2f}', (x1, y1-10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)

    # Encode image to base64 for sending back to frontend
    _, buffer = cv2.imencode('.jpg', img)
    img_str = base64.b64encode(buffer).decode('utf-8')

    # Add new record to historical records
    current_time = datetime.now().strftime("%H:%M CST")
    detection_result = "Phone detected" if any(c == 0 for c in classes) else "No phone"
    confidence = f'{max(confidences) * 100:.0f}%' if confidences.size else '0%'
    historical_records.append({"date": "2025-08-28", "time": current_time, "detection": detection_result, "confidence": confidence})

    return jsonify({'image': img_str, 'detection': detection_result, 'confidence': confidence, 'alert': any(c == 0 for c in classes)})

# Route for filtering historical records by date
@app.route('/filter_records', methods=['POST'])
def filter_records():
    date = request.form.get('date')
    filtered_records = [record for record in historical_records if record["date"] == date]
    return jsonify({'records': filtered_records})

if __name__ == '__main__':
    app.run(debug=True)