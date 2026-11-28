import face_recognition
import cv2
import numpy as np
import glob

images = glob.glob('data/*.jpg')

known_faces = [face_recognition.face_encodings(cv2.imread(image))[0] for image in images]
known_names = [image[5:-4] for image in images]

cap = cv2.VideoCapture(0)
while True:
    frame = cap.read()[1]
    frame = cv2.flip(frame, 1)

    faces_locations = face_recognition.face_locations(frame)

    if len(faces_locations):
        faces_encodings = face_recognition.face_encodings(frame, faces_locations)

        for face_encoding, face_location in zip(faces_encodings, faces_locations):
            matches = face_recognition.compare_faces(known_faces, face_encoding)
            accuracy_distance = face_recognition.face_distance(known_faces, face_encoding)
            nearst_face_index = np.argmin(accuracy_distance)
            if matches[nearst_face_index]:
                name = known_names[nearst_face_index]
            else:
                name = "Unknown"

            x1, y1, x2, y2 = face_location[-1:] + face_location[:-1]
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 2)
            cv2.putText(frame, name, (x1, y2 + 25), cv2.FONT_HERSHEY_DUPLEX, 1, (255, 255, 255), 1)

    cv2.imshow('Face Recognition', frame)
    if cv2.waitKey(1) == 27:
        break
cap.release()
cv2.destroyAllWindows()
