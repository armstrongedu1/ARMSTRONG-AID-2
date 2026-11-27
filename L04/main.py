import cv2
import mediapipe as mp

# define hand algorithm
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(max_num_hands=4)

# define drawing and drawing style
mp_drawing = mp.solutions.drawing_utils
mp_style = mp.solutions.drawing_styles

cap = cv2.VideoCapture(0)
while True:
    frame = cap.read()[1]
    frame = cv2.flip(frame, 1)

    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    processing = hands.process(rgb_frame)  # process frame to get hands

    if processing.multi_hand_landmarks:  # check if there is hands on camera or not
        for hand_landmarks in processing.multi_hand_landmarks:  # loop on hands
            # mp_drawing.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS) # (basic drawing) image, points of hand, connection between points
            mp_drawing.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS, mp_style.get_default_hand_landmarks_style(), mp_style.get_default_hand_connections_style())

    cv2.imshow('Hands Detection', frame)
    if cv2.waitKey(1) == 27:
        break

cap.release()
cv2.destroyAllWindows()
