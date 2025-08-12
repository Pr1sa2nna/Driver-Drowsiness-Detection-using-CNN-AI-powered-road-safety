import cv2
import mediapipe as mp
import numpy as np
import os
from datetime import datetime

# Create output folder
output_folder = "fatigue_subject"
os.makedirs(output_folder, exist_ok=True)

# Initialize MediaPipe
mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(static_image_mode=False, max_num_faces=1)
mp_drawing = mp.solutions.drawing_utils
drawSpec=mp_drawing.DrawingSpec(thickness=1,circle_radius=1)

# EAR function
def eye_aspect_ratio(landmarks, eye_indices, img_w, img_h):
    points = np.array([(int(landmarks[i].x * img_w), int(landmarks[i].y * img_h)) for i in eye_indices])
    A = np.linalg.norm(points[1] - points[5])
    B = np.linalg.norm(points[2] - points[4])
    C = np.linalg.norm(points[0] - points[3])
    ear = (A + B) / (2.0 * C)
    return ear

# Eye landmark indices
LEFT_EYE = [362, 385, 387, 263, 373, 380]
RIGHT_EYE = [33, 160, 158, 133, 153, 144]

# EAR and frame threshold
EAR_THRESHOLD = 0.25
CONSEC_FRAMES = 20
counter = 0

# Start webcam
cap = cv2.VideoCapture(0)
print("[INFO] Webcam started. Press ESC or Q to stop.")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    h, w, _ = frame.shape
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = face_mesh.process(rgb_frame)

    status = "Awake"

    if results.multi_face_landmarks:
        for face_landmarks in results.multi_face_landmarks:
            mp_drawing.draw_landmarks(frame,face_landmarks,mp_face_mesh.FACEMESH_CONTOURS,drawSpec,drawSpec)
            
            for id ,lm in enumerate(face_landmarks.landmark):
                ih,iw,_=frame.shape
                x,y=int(lm.x*iw),int(lm.y*ih)
                cv2.putText(frame,str(id),(x,y),cv2.FONT_HERSHEY_PLAIN,0.5,(0,255,0),1)

            left_ear = eye_aspect_ratio(face_landmarks.landmark, LEFT_EYE, w, h)
            right_ear = eye_aspect_ratio(face_landmarks.landmark, RIGHT_EYE, w, h)
            avg_ear = (left_ear + right_ear) / 2.0

            if avg_ear < EAR_THRESHOLD:
                counter += 1
                if counter >= CONSEC_FRAMES:
                    # ======== 📸 SCREENSHOT CAPTURE CODE =========
                    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                    filename = os.path.join(output_folder, f"sleep_{timestamp}.jpg")
                    cv2.imwrite(filename, frame)
                    print(f"[SAVED] Drowsiness detected. Screenshot saved at: {filename}")
                    # ============================================
                    status = "Drowsy"
                    counter = 0  # Reset after saving
            else:
                counter = 0
                status = "Awake"
                

        

    # Display status on frame
    cv2.putText(frame, f"Status: {status}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 
                1, (0, 0, 255) if status == "Drowsy" else (0, 255, 0), 2)

    cv2.imshow("Driver Drowsiness Detection", frame)

    # Press ESC or 'q' to quit
    key = cv2.waitKey(1) & 0xFF
    if key == 27 or key == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()