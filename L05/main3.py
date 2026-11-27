import cv2
import mediapipe as mp
import math

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(max_num_hands=2)

# mp_drawing = mp.solutions.drawing_utils
# mp_style = mp.solutions.drawing_styles

floating = cv2.imread('object.jpg')
floating = cv2.resize(floating, (60, 60))
floating_x, floating_y = 0, 0
floating_h, floating_w, _ = floating.shape

cap = cv2.VideoCapture(0)
while True:
    frame = cap.read()[1]
    frame = cv2.flip(frame, 1)

    h = frame.shape[0]
    w = frame.shape[1]

    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    processing = hands.process(rgb_frame)

    if processing.multi_hand_landmarks:
        for hand_landmarks in processing.multi_hand_landmarks:
            # mp_drawing.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS, mp_style.get_default_hand_landmarks_style(), mp_style.get_default_hand_connections_style())

            one_hand_landmarks = []  # list to contain all positions of landmarks of this hand only

            for landmark in hand_landmarks.landmark:  # Fill list with x and y positions of each landmark
                one_hand_landmarks.append([landmark.x, landmark.y])

            hand_index = processing.multi_hand_landmarks.index(hand_landmarks)  # id of hand
            hand_label = processing.multi_handedness[hand_index].classification[0].label  # label of hand (right or left)

            thumb = (int(one_hand_landmarks[4][0] * w), int(one_hand_landmarks[4][1] * h))
            index = (int(one_hand_landmarks[8][0] * w), int(one_hand_landmarks[8][1] * h))
            dist = int(math.dist(thumb, index) / 20)

            if hand_label == "Right":
                if (index[0] > floating_w) and (index[1] > floating_h) and (index[0] < w) and (index[1] < h):
                    if dist > 1:
                        floating_x, floating_y = (index[0] - floating_w), (index[1] - floating_h)
                        frame[floating_y:index[1], floating_x:index[0]] = floating
                    else:
                        if (index[0] > floating_x) and (index[1] > floating_y):
                            floating = cv2.resize(floating, ((index[0] - floating_x), (index[1] - floating_y)))
                            floating_h, floating_w, _ = floating.shape
                            frame[floating_y:index[1], floating_x:index[0]] = floating

            if hand_label == "Left":
                if (index[0] > 0) and (index[1] > floating_h) and (index[0] < w - floating_w) and (index[1] < h):
                    if dist > 1:
                        floating_x, floating_y = (index[0]), (index[1] - floating_h)
                        frame[floating_y:index[1], index[0]:floating_x + floating_w] = floating
                    else:
                        if (index[0] < floating_x + floating_w) and (index[1] > floating_y):
                            floating = cv2.resize(floating, (((floating_x + floating_w) - index[0]), (index[1] - floating_y)))
                            floating_x = index[0]
                            floating_h, floating_w, _ = floating.shape
                            frame[floating_y:index[1], index[0]:floating_x + floating_w] = floating

    cv2.imshow('Augmented Reality (floating object)', frame)

    key = cv2.waitKey(1)
    if key == 27:
        break
    if key == ord('r'):
        floating = cv2.resize(floating, (60, 60))
        floating_x, floating_y = 0, 0
        floating_h, floating_w, _ = floating.shape

cap.release()
cv2.destroyAllWindows()
