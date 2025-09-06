import cv2
import mediapipe as mp
import numpy as np
import time
from collections import deque
from flask import Flask, Response, jsonify, render_template, request, send_file
import webbrowser
import threading
from datetime import datetime, timedelta
from database import ConcentrationDB
import io
import csv

app = Flask(__name__)

# Initialize database
db = ConcentrationDB()

mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(refine_landmarks=True)
mp_drawing = mp.solutions.drawing_utils
from mediapipe.python.solutions.drawing_utils import DrawingSpec

LEFT_EYE = [33, 160, 158, 133, 153, 144]
RIGHT_EYE = [362, 385, 387, 263, 373, 380]

# Shared state
latest_frame_jpeg = None
current_session_id = None
session_start_time = None
metrics = {
    'concentration': 0,
    'blink_rate_per_min': 0,
    'blinks_total': 0,
    'distraction': 0,
    'gaze': 'Center',
    'fps': 0.0,
    'face_detected': False,
    'session_active': False,
    'session_duration': 0,
}

# Internals for processing
score_history = deque(maxlen=10)
gaze_history = deque(maxlen=5)
blink_timestamps = deque()
blink_count_total = 0
prev_blink = False
distraction = 0


def classify_gaze(horiz: float, vert: float, center_thresh: float = 0.3) -> str:
    if abs(horiz) < center_thresh and abs(vert) < center_thresh:
        return 'Center'
    if abs(horiz) > abs(vert):
        return 'Right' if horiz > 0 else 'Left'
    else:
        return 'Down' if vert > 0 else 'Up'


def get_normalized_gaze(landmarks):
    left_eye_left = landmarks[33].x
    left_eye_right = landmarks[133].x
    left_iris_x = landmarks[468].x
    right_eye_left = landmarks[362].x
    right_eye_right = landmarks[263].x
    right_iris_x = landmarks[473].x

    left_eye_top = landmarks[159].y
    left_eye_bottom = landmarks[145].y
    left_iris_y = landmarks[468].y
    right_eye_top = landmarks[386].y
    right_eye_bottom = landmarks[374].y
    right_iris_y = landmarks[473].y

    left_h = 2 * ((left_iris_x - left_eye_left) / (left_eye_right - left_eye_left) - 0.5)
    right_h = 2 * ((right_iris_x - right_eye_left) / (right_eye_right - right_eye_left) - 0.5)
    horiz = (left_h + right_h) / 2

    left_v = 2 * ((left_iris_y - left_eye_top) / (left_eye_bottom - left_eye_top) - 0.5)
    right_v = 2 * ((right_iris_y - right_eye_top) / (right_eye_bottom - right_eye_top) - 0.5)
    vert = (left_v + right_v) / 2
    return horiz, vert


def eye_aspect_ratio(landmarks, eye_points, image_w, image_h):
    points = []
    for idx in eye_points:
        lm = landmarks[idx]
        x, y = int(lm.x * image_w), int(lm.y * image_h)
        points.append((x, y))
    A = np.linalg.norm(np.array(points[1]) - np.array(points[5]))
    B = np.linalg.norm(np.array(points[2]) - np.array(points[4]))
    C = np.linalg.norm(np.array(points[0]) - np.array(points[3]))
    ear = (A + B) / (2.0 * C)
    return ear


def is_blinking(ear, threshold=0.2):
    return ear < threshold


def get_head_pose_score(landmarks, image_w, image_h):
    nose = landmarks[1]
    x = nose.x * image_w
    y = nose.y * image_h
    d = np.linalg.norm(np.array([x - image_w / 2, y - image_h / 2]))
    
    # More lenient head position scoring
    if d < 0.2 * image_w:
        return 1.0  # Perfect center
    elif d < 0.4 * image_w:
        return 0.8  # Good position
    elif d < 0.6 * image_w:
        return 0.6  # Fair position
    else:
        return 0.0  # Poor position

def get_gaze_score(landmarks, image_w, image_h):
    # Use the normalized gaze calculation for better accuracy
    gaze_x, gaze_y = get_normalized_gaze(landmarks)
    
    # More lenient center detection
    if abs(gaze_x) < 0.4 and abs(gaze_y) < 0.4:
        return 1.0  # Perfect center
    elif abs(gaze_x) < 0.6 and abs(gaze_y) < 0.6:
        return 0.8  # Good center
    elif abs(gaze_x) < 0.8 and abs(gaze_y) < 0.8:
        return 0.6  # Fair center
    else:
        return 0.0  # Off center


def compute_concentration_score(gaze, head_pose, blink_rate=0):
    # Enhanced scoring that can reach 100%
    base_score = 0.5 * gaze + 0.5 * head_pose
    
    # Blink rate bonus: normal range is 15-25 blinks/min
    if 15 <= blink_rate <= 25:
        blink_bonus = 0.3  # Perfect blink rate gives big bonus
    elif 10 <= blink_rate <= 35:
        blink_bonus = 0.2  # Good range
    elif 5 <= blink_rate <= 45:
        blink_bonus = 0.1  # Acceptable
    else:
        blink_bonus = 0.0  # Abnormal but not penalized heavily
    
    # Additional focus bonus for sustained good behavior
    focus_bonus = 0.0
    if gaze == 1.0 and head_pose == 1.0:  # Perfect gaze and head position
        focus_bonus = 0.2
    
    final_score = base_score + blink_bonus + focus_bonus
    return round(max(0, min(100, final_score * 100)), 2)


def processing_loop():
    global latest_frame_jpeg, metrics, blink_count_total, prev_blink, distraction
    cap = cv2.VideoCapture(0)
    last_time = time.time()
    while True:
        ret, frame = cap.read()
        if not ret:
            time.sleep(0.02)
            continue

        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image_h, image_w, _ = frame.shape
        results = face_mesh.process(frame_rgb)

        if results.multi_face_landmarks:
            metrics['face_detected'] = True
            for face_landmarks in results.multi_face_landmarks:
                landmarks = face_landmarks.landmark

                left_ear = eye_aspect_ratio(landmarks, LEFT_EYE, image_w, image_h)
                right_ear = eye_aspect_ratio(landmarks, RIGHT_EYE, image_w, image_h)
                avg_ear = (left_ear + right_ear) / 2

                blink = is_blinking(avg_ear)
                if blink and not prev_blink:
                    blink_count_total += 1
                    blink_timestamps.append(time.time())
                prev_blink = blink

                now = time.time()
                while blink_timestamps and now - blink_timestamps[0] > 60:
                    blink_timestamps.popleft()
                blinks_per_minute = len(blink_timestamps)

                gaze_x, gaze_y = get_normalized_gaze(landmarks)
                gaze_history.append((gaze_x, gaze_y))
                avg_gaze_x = sum([g[0] for g in gaze_history]) / len(gaze_history)
                avg_gaze_y = sum([g[1] for g in gaze_history]) / len(gaze_history)
                gaze_label = classify_gaze(avg_gaze_x, avg_gaze_y)
                gaze_score = get_gaze_score(landmarks, image_w, image_h)

                head_score = get_head_pose_score(landmarks, image_w, image_h)
                concentration = compute_concentration_score(gaze_score, head_score, blinks_per_minute)
                score_history.append(concentration)
                smooth_score = int(np.mean(score_history)) if len(score_history) > 0 else 0

                if smooth_score < 40:
                    distraction += 1
                else:
                    distraction = 0

                # Draw overlays for the stream
                mp_drawing.draw_landmarks(
                    frame,
                    face_landmarks,
                    mp_face_mesh.FACEMESH_CONTOURS,
                    landmark_drawing_spec=DrawingSpec(color=(0, 200, 0), thickness=1, circle_radius=1),
                    connection_drawing_spec=DrawingSpec(color=(0, 150, 255), thickness=1)
                )

                cv2.putText(frame, f"Concentration: {smooth_score}%", (30, 40),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
                cv2.putText(frame, f"Blinks: {blink_count_total}", (30, 230),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
                cv2.putText(frame, f"Blink rate: {blinks_per_minute}/min", (30, 260),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                cv2.putText(frame, f"Gaze: {gaze_label}", (30, 290),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0) if gaze_label == 'Center' else (0, 0, 255), 2)

                metrics.update({
                    'concentration': smooth_score,
                    'blink_rate_per_min': blinks_per_minute,
                    'blinks_total': blink_count_total,
                    'distraction': distraction,
                    'gaze': gaze_label,
                })
                
                # Add data point to current session if active
                if current_session_id:
                    db.add_data_point(
                        current_session_id, 
                        smooth_score, 
                        blinks_per_minute, 
                        distraction, 
                        gaze_label, 
                        True
                    )
        else:
            # No face detected
            metrics['face_detected'] = False
            metrics.update({
                'concentration': 0,
                'blink_rate_per_min': 0,
                'distraction': 999,  # High distraction when no face
                'gaze': 'Unknown',
            })
            
            # Add data point for no face if session active
            if current_session_id:
                db.add_data_point(
                    current_session_id, 
                    0, 
                    0, 
                    999, 
                    'Unknown', 
                    False
                )
            
            # Draw "No Face Detected" text on frame
            cv2.putText(frame, "NO FACE DETECTED", (30, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 3)

        # Update FPS metric
        now = time.time()
        dt = now - last_time
        if dt > 0:
            metrics['fps'] = round(1.0 / dt, 1)
        last_time = now
        cv2.putText(frame, f"FPS: {metrics['fps']:.1f}", (frame.shape[1] - 120, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 200, 0), 2)

        # Encode to JPEG for streaming
        ret2, jpeg = cv2.imencode('.jpg', frame)
        if ret2:
            latest_frame_jpeg = jpeg.tobytes()

    cap.release()


@app.route('/')
def index():
    return render_template('index.html')

@app.route('/analytics')
def analytics():
    return render_template('analytics.html')


def mjpeg_stream():
    global latest_frame_jpeg
    boundary = b'--frame\r\n'
    while True:
        if latest_frame_jpeg is None:
            time.sleep(0.02)
            continue
        yield (boundary + b'Content-Type: image/jpeg\r\n\r\n' + latest_frame_jpeg + b'\r\n')


@app.route('/video_feed')
def video_feed():
    return Response(mjpeg_stream(), mimetype='multipart/x-mixed-replace; boundary=frame')


@app.route('/metrics')
def get_metrics():
    # Update session duration
    if current_session_id and session_start_time:
        metrics['session_duration'] = int((datetime.now() - session_start_time).total_seconds())
        metrics['session_active'] = True
    else:
        metrics['session_active'] = False
        metrics['session_duration'] = 0
    
    return jsonify(metrics)

@app.route('/session/start', methods=['POST'])
def start_session():
    global current_session_id, session_start_time
    
    data = request.get_json() or {}
    notes = data.get('notes', '')
    
    current_session_id = db.start_session(notes)
    session_start_time = datetime.now()
    
    return jsonify({
        'success': True,
        'session_id': current_session_id,
        'message': 'Session started successfully'
    })

@app.route('/session/stop', methods=['POST'])
def stop_session():
    global current_session_id, session_start_time
    
    if not current_session_id:
        return jsonify({
            'success': False,
            'message': 'No active session to stop'
        })
    
    # End session and get summary
    summary = db.end_session(current_session_id)
    
    current_session_id = None
    session_start_time = None
    
    return jsonify({
        'success': True,
        'summary': summary,
        'message': 'Session stopped successfully'
    })

@app.route('/analytics/history')
def get_session_history():
    days = request.args.get('days', 7, type=int)
    sessions = db.get_session_history(days)
    
    # Convert to list of dicts for JSON response
    history = []
    for session in sessions:
        history.append({
            'id': session[0],
            'start_time': session[1],
            'end_time': session[2],
            'total_duration': session[3],
            'avg_concentration': session[4],
            'max_concentration': session[5],
            'min_concentration': session[6],
            'total_blinks': session[7],
            'avg_blink_rate': session[8],
            'distraction_count': session[9],
            'focus_time': session[10],
            'distraction_time': session[11],
            'notes': session[12]
        })
    
    return jsonify(history)

@app.route('/analytics/trends')
def get_productivity_trends():
    days = request.args.get('days', 30, type=int)
    trends = db.get_productivity_trends(days)
    
    # Convert to list of dicts
    trend_data = []
    for trend in trends:
        trend_data.append({
            'date': trend[0],
            'avg_concentration': trend[1],
            'focus_ratio': trend[2],
            'session_count': trend[3]
        })
    
    return jsonify(trend_data)

@app.route('/analytics/weekly')
def get_weekly_report():
    start_date_str = request.args.get('start_date')
    if start_date_str:
        start_date = datetime.fromisoformat(start_date_str)
    else:
        start_date = datetime.now() - timedelta(days=7)
    
    report = db.get_weekly_report(start_date)
    
    # Convert to list of dicts
    weekly_data = []
    for day in report:
        weekly_data.append({
            'date': day[0],
            'sessions': day[1],
            'avg_concentration': day[2],
            'total_focus_time': day[3],
            'total_distraction_time': day[4],
            'total_blinks': day[5]
        })
    
    return jsonify(weekly_data)

@app.route('/export/csv')
def export_csv():
    days = request.args.get('days', 30, type=int)
    csv_data = db.export_to_csv(days)
    
    # Create CSV in memory
    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerows(csv_data)
    
    # Create response
    output.seek(0)
    return Response(
        output.getvalue(),
        mimetype='text/csv',
        headers={
            'Content-Disposition': f'attachment; filename=concentration_data_{days}days.csv'
        }
    )


def start_processing_thread():
    t = threading.Thread(target=processing_loop, daemon=True)
    t.start()


def _open_browser():
    try:
        webbrowser.open_new_tab('http://localhost:5000')
    except Exception:
        pass


if __name__ == '__main__':
    # Start processing thread and open the browser shortly after server start
    start_processing_thread()
    threading.Timer(1.0, _open_browser).start()
    app.run(host='0.0.0.0', port=5000, debug=False)


