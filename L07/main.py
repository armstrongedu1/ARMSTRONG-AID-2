import cv2
import mediapipe as mp

mp_face_detection = mp.solutions.face_detection
face_detection = mp_face_detection.FaceDetection()

mp_drawing = mp.solutions.drawing_utils

cap = cv2.VideoCapture(0)
while True:
    frame = cap.read()[1]
    frame = cv2.flip(frame, 1)

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    processing = face_detection.process(rgb)

    if processing.detections:
        for detection in processing.detections:
            mp_drawing.draw_detection(frame, detection)

    cv2.imshow('Face Detection', frame)
    if cv2.waitKey(1) == 27:
        break

cap.release()
cv2.destroyAllWindows()
