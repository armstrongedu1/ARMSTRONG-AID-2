import face_recognition
import cv2
import numpy as np

obama = face_recognition.load_image_file("data/obama.png")
obama_encoding = face_recognition.face_encodings(obama)[0]

trump = face_recognition.load_image_file("data/trump.jpg")
trump_encoding = face_recognition.face_encodings(trump)[0]

biden = face_recognition.load_image_file("data/biden.jpg")
biden_encoding = face_recognition.face_encodings(biden)[0]

known_faces = [obama_encoding, trump_encoding, biden_encoding]
known_names = ['Obama', 'Trump', 'Biden']

cap = cv2.VideoCapture(0)
while True:
    frame = cap.read()[1]
    frame = cv2.flip(frame, 1)

    faces_locations = face_recognition.face_locations(frame)

    if len(faces_locations):
        faces_encodings = face_recognition.face_encodings(frame, faces_locations)

        for face_encoding, face_location in zip(faces_encodings, faces_locations):
            matches = face_recognition.compare_faces(known_faces, face_encoding)
            face_distances = face_recognition.face_distance(known_faces, face_encoding)
            nearest_face_index = np.argmin(face_distances)
            if matches[nearest_face_index]:
                name = known_names[nearest_face_index]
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
