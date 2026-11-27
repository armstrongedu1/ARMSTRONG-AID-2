import cv2
import mediapipe as mp

mp_face_detection = mp.solutions.face_detection
face_detection = mp_face_detection.FaceDetection()

# mp_drawing = mp.solutions.drawing_utils

gender_list = ['Male', 'Female']
gender = cv2.dnn.readNet('gender_net.caffemodel', 'gender_deploy.prototxt')

age_list = ['(0-5)', '(5-10)', '(10-20)', '(20-30)', '(30-45)', '(45-60)', '(60-80)', '(80-100)']
age = cv2.dnn.readNet('age_net.caffemodel', 'age_deploy.prototxt')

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

            blob = cv2.dnn.blobFromImage(frame, size=(227, 227))
            # for more accuracy "blob = cv2.dnn.blobFromImage(frame, size=(227, 227), mean=(115, 88, 78))"

            gender.setInput(blob)
            gender_prediction = gender.forward()
            gender_result = gender_list[gender_prediction[0].argmax()]

            age.setInput(blob)
            age_prediction = age.forward()
            age_result = age_list[age_prediction[0].argmax()]

            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 4)
            cv2.putText(frame, str(gender_result), (x1, y1 - 20), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            cv2.putText(frame, str(age_result), (x2, y1 - 20), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

    cv2.imshow('Gender & Age Detection', frame)
    if cv2.waitKey(1) == 27:
        break

cap.release()
cv2.destroyAllWindows()
