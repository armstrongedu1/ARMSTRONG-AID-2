import face_recognition
import cv2
import numpy as np
import glob
import tkinter as tk
from tkinter import messagebox
from PIL import Image, ImageTk

files = glob.glob('data/' + '*.jpg')
known_names = [file[5:-4] for file in files]
known_faces = [face_recognition.face_encodings(cv2.imread(file))[0] for file in files]

frame_copy = ''


def add_person():
    name = entry.get()
    if not (name in known_names):
        known_faces.append(face_recognition.face_encodings(frame_copy)[0])
        known_names.append(name)
        cv2.imwrite('data/' + name + '.jpg', frame_copy)
        messagebox.showinfo('Successful Operation', 'This person has been successfully added')
        root.destroy()
    else:
        messagebox.showerror('Redundant Data', 'This name already exist')
        root.destroy()


def close():
    root.destroy()


cap = cv2.VideoCapture(0)

while True:
    _, frame = cap.read()
    frame = cv2.flip(frame, 1)
    frame_copy = frame.copy()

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

    k = cv2.waitKey(1)

    if k == 27:
        break
    elif k == 32:
        cv2.destroyAllWindows()
        root = tk.Tk()
        root.geometry("640x520")

        img = cv2.cvtColor(frame_copy, cv2.COLOR_BGR2RGB)
        img = Image.fromarray(img)

        img = ImageTk.PhotoImage(image=img)

        face = tk.Label(root, image=img)
        face.place(x=0, y=0)

        entry = tk.Entry(root)
        entry.place(x=10, y=490, width=300)

        add = tk.Button(root, text="Add", command=add_person)
        add.place(x=330, y=487, width=50)

        cancel = tk.Button(text='Cancel', command=close)
        cancel.place(x=550, y=487, width=80)

        root.mainloop()

cap.release()
cv2.destroyAllWindows()
