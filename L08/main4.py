import cv2
import mediapipe as mp

from tensorflow.keras.preprocessing.image import img_to_array
from tensorflow.keras.models import load_model
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

import numpy as np

mp_face_detection = mp.solutions.face_detection
face_detection = mp_face_detection.FaceDetection()

# mp_drawing = mp.solutions.drawing_utils

model = load_model('mask_recog.h5')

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
            face = frame[x1:x2, y1:y2]

            if face.shape[0] > 0 and face.shape[1] > 0:
                face = cv2.resize(face, (224, 224))
                face = img_to_array(face)
                face = np.expand_dims(face, axis=0)
                face = preprocess_input(face)
                mask, without_mask = model.predict(face)[0]
                label = "Mask" if mask > without_mask else "No Mask"
                # to show label and accuracy "label = label + ': ' + str(int(max(mask, withoutMask) * 100))"
                color = (0, 255, 0) if label == "Mask" else (0, 0, 255)

                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 4)
                cv2.putText(frame, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)

    cv2.imshow('Mask Detection', frame)
    if cv2.waitKey(1) == 27:
        break

cap.release()
cv2.destroyAllWindows()
