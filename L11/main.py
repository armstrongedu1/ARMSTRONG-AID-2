import face_recognition

known = face_recognition.load_image_file("data/trump.jpg")
known_encoding = face_recognition.face_encodings(known)[0]

unknown = face_recognition.load_image_file("unknown.png")
unknown_encoding = face_recognition.face_encodings(unknown)[0]

result = face_recognition.compare_faces([known_encoding], unknown_encoding)

if result[0]:
    print("it's pic of trump")
else:
    print("it's not a pic of trump")
