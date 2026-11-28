import cv2
import mediapipe as mp

mp_holistic = mp.solutions.holistic
holistic = mp_holistic.Holistic()

mp_drawing = mp.solutions.drawing_utils
mp_style = mp.solutions.drawing_styles

cap = cv2.VideoCapture(0)
while True:
    frame = cap.read()[1]
    frame = cv2.flip(frame, 1)

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    processing = holistic.process(rgb)

    mp_drawing.draw_landmarks(frame, processing.right_hand_landmarks, mp_holistic.HAND_CONNECTIONS, mp_style.get_default_hand_landmarks_style(), mp_style.get_default_hand_connections_style())
    mp_drawing.draw_landmarks(frame, processing.left_hand_landmarks, mp_holistic.HAND_CONNECTIONS, mp_style.get_default_hand_landmarks_style(), mp_style.get_default_hand_connections_style())

    mp_drawing.draw_landmarks(frame, processing.face_landmarks, mp_holistic.FACEMESH_CONTOURS, None, mp_style.get_default_face_mesh_contours_style())
    mp_drawing.draw_landmarks(frame, processing.face_landmarks, mp_holistic.FACEMESH_TESSELATION, None, mp_style.get_default_face_mesh_tesselation_style())

    mp_drawing.draw_landmarks(frame, processing.pose_landmarks, mp_holistic.POSE_CONNECTIONS, mp_style.get_default_pose_landmarks_style())

    cv2.imshow('Holistic Detection', frame)
    if cv2.waitKey(1) == 27:
        break

cap.release()
cv2.destroyAllWindows()
