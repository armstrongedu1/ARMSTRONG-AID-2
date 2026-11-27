import cv2
import mediapipe as mp
import math

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(max_num_hands=4)

mp_drawing = mp.solutions.drawing_utils
mp_style = mp.solutions.drawing_styles

cap = cv2.VideoCapture(0)
while True:
    frame = cap.read()[1]
    frame = cv2.flip(frame, 1)

    h = frame.shape[0]
    w = frame.shape[1]

    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    processing = hands.process(rgb_frame)

    allFingersCount = 0  # count all up fingers for all hands on screen

    if processing.multi_hand_landmarks:
        for hand_landmarks in processing.multi_hand_landmarks:
            mp_drawing.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS, mp_style.get_default_hand_landmarks_style(), mp_style.get_default_hand_connections_style())

            fingersCount = 0  # count fingers for one hand
            one_hand_landmarks = []  # list to contain all positions of landmarks of this hand only

            for landmark in hand_landmarks.landmark:  # Fill list with x and y positions of each landmark
                one_hand_landmarks.append([landmark.x, landmark.y])

            # Thumb finger
            if (one_hand_landmarks[4][0] > one_hand_landmarks[17][0]) and (one_hand_landmarks[4][0] > one_hand_landmarks[2][0]):
                fingersCount += 1
            elif (one_hand_landmarks[4][0] < one_hand_landmarks[17][0]) and (one_hand_landmarks[4][0] < one_hand_landmarks[2][0]):
                fingersCount += 1

            # Other fingers
            if one_hand_landmarks[8][1] < one_hand_landmarks[6][1]:
                fingersCount += 1
            if one_hand_landmarks[12][1] < one_hand_landmarks[10][1]:
                fingersCount += 1
            if one_hand_landmarks[16][1] < one_hand_landmarks[14][1]:
                fingersCount += 1
            if one_hand_landmarks[20][1] < one_hand_landmarks[18][1]:
                fingersCount += 1

            allFingersCount += fingersCount

            hand_index = processing.multi_hand_landmarks.index(hand_landmarks)  # id of hand
            hand_label = processing.multi_handedness[hand_index].classification[0].label  # label of hand (right or left)

            point_1 = (int(one_hand_landmarks[4][0] * w), int(one_hand_landmarks[4][1] * h))
            point_2 = (int(one_hand_landmarks[8][0] * w), int(one_hand_landmarks[8][1] * h))
            dist = int(math.dist(point_1, point_2) / 20)

            cv2.putText(frame, hand_label, (int(one_hand_landmarks[0][0] * w), int(one_hand_landmarks[0][1] * h) + 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2)
            cv2.putText(frame, "Fingers: " + str(fingersCount), (int(one_hand_landmarks[0][0] * w), int(one_hand_landmarks[0][1] * h) + 70), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            cv2.putText(frame, "Distance: " + str(dist), (int(one_hand_landmarks[0][0] * w), int(one_hand_landmarks[0][1] * h) + 100), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
            cv2.line(frame, point_1, point_2, (0, 0, 255), 2)

        cv2.putText(frame, str(allFingersCount), (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 3, (0, 0, 255), 10)

    cv2.imshow('Hands Detection', frame)
    if cv2.waitKey(1) == 27:
        break

cap.release()
cv2.destroyAllWindows()
