import cv2
import mediapipe as mp
from fer import FER

mp_face_detection = mp.solutions.face_detection
face_detection = mp_face_detection.FaceDetection()

# mp_drawing = mp.solutions.drawing_utils

emo_detector = FER()
# for more accuracy "emo_detector = FER(mtcnn=True)"

cap = cv2.VideoCapture(0)
while True:
    frame = cap.read()[1]
    frame = cv2.flip(frame, 1)

    h, w, _ = frame.shape

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    processing = face_detection.process(rgb)

    if processing.detections:
        for detection in processing.detections:
            # mp_drawing.draw_detection(frame, detection)
            face_boundary = detection.location_data.relative_bounding_box
            x1 = int(face_boundary.xmin * w)
            y1 = int(face_boundary.ymin * h)
            x2 = int(face_boundary.width * w) + x1
            y2 = int(face_boundary.height * h) + y1

            emotion, score = emo_detector.top_emotion(frame)
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 4)
            cv2.putText(frame, str(emotion) + ': ' + str(int(score * 100)) + '%', (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)

    cv2.imshow('Emotions Detection', frame)
    if cv2.waitKey(1) == 27:
        break

cap.release()
cv2.destroyAllWindows()
