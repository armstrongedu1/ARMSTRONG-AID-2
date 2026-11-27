import cv2
import mediapipe as mp
import random
import numpy as np

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(max_num_hands=1)

mp_drawing = mp.solutions.drawing_utils
mp_style = mp.solutions.drawing_styles

game_images = [cv2.imread('rock.jpg'),
               cv2.imread('scissor.jpg'),
               cv2.imread('paper.jpg'),
               cv2.imread('rsp.jpg'),
               cv2.imread('rspv.jpg')]

win, draw, lose = 0, 0, 0
play = ''

cap = cv2.VideoCapture(0)
while True:
    frame = cap.read()[1]
    frame = cv2.flip(frame, 1)

    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    processing = hands.process(rgb_frame)

    if processing.multi_hand_landmarks:
        hand_landmarks = processing.multi_hand_landmarks[0]
        mp_drawing.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS, mp_style.get_default_hand_landmarks_style(), mp_style.get_default_hand_connections_style())

    key = cv2.waitKey(1)

    if key == 32:
        while True:
            t = 3
            while t:
                frame = game_images[3].copy()
                frame = cv2.resize(frame, (850, 480))
                cv2.putText(frame, str(t), (400, 100), cv2.FONT_HERSHEY_SIMPLEX, 3, (255, 0, 0), 10)
                cv2.imshow('RSP game', frame)
                cv2.waitKey(1000)
                t -= 1
            r = random.randint(0, 2)
            random_img = game_images[r]

            frame = cap.read()[1]
            frame = cv2.flip(frame, 1)

            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            processing = hands.process(rgb_frame)

            if processing.multi_hand_landmarks:
                hand_landmarks = processing.multi_hand_landmarks[0]
                # mp_drawing.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS, mp_style.get_default_hand_landmarks_style(), mp_style.get_default_hand_connections_style())

                fingersCount = 0
                one_hand_landmarks = []

                for landmark in hand_landmarks.landmark:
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

                statue = 0  # 1 user win /  0 draw / -1 user lose

                # if computer rock
                if r == 0 and fingersCount <= 1:
                    statue = 0
                    play = 'Rock'
                elif r == 0 and fingersCount <= 3:
                    statue = -1
                    play = 'Scissor'
                elif r == 0 and fingersCount <= 5:
                    statue = 1
                    play = 'Paper'

                    # if computer scissor
                if r == 1 and fingersCount <= 1:
                    statue = 1
                    play = 'Rock'
                elif r == 1 and fingersCount <= 3:
                    statue = 0
                    play = 'Scissor'
                elif r == 1 and fingersCount <= 5:
                    statue = -1
                    play = 'Paper'

                # if computer Paper
                if r == 2 and fingersCount <= 1:
                    statue = -1
                    play = 'Rock'
                elif r == 2 and fingersCount <= 3:
                    statue = 1
                    play = 'Scissor'
                elif r == 2 and fingersCount <= 5:
                    statue = 0
                    play = 'Paper'

                if statue == 1:
                    win += 1
                    cv2.putText(frame, play + " / You Win", (20, 400), cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 255, 0), 4)
                elif statue == -1:
                    lose += 1
                    cv2.putText(frame, play + " / You Lose", (20, 400), cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 0, 255), 4)
                elif statue == 0:
                    draw += 1
                    cv2.putText(frame, play + " / We Draw", (20, 400), cv2.FONT_HERSHEY_SIMPLEX, 2, (255, 0, 0), 4)
            else:
                cv2.putText(frame, "No Hand Detect", (20, 400), cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 0, 0), 2)

            cv2.putText(frame, "Win: " + str(win), (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 3)
            cv2.putText(frame, "Draw: " + str(draw), (220, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 3)
            cv2.putText(frame, "lose: " + str(lose), (420, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 3)

            side_img = cv2.resize(random_img, (210, 480))
            frame = np.concatenate((side_img, frame), axis=1)

            cv2.imshow('RSP game', frame)
            k = cv2.waitKey(3000)
            if k == 32 or k == 27:
                break
            if k == ord('r'):
                win, draw, lose = 0, 0, 0

    cv2.putText(frame, "Win: " + str(win), (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 3)
    cv2.putText(frame, "Draw: " + str(draw), (220, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 3)
    cv2.putText(frame, "lose: " + str(lose), (420, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 3)

    side_img = cv2.resize(game_images[4], (210, 480))
    frame = np.concatenate((side_img, frame), axis=1)

    cv2.imshow('RSP game', frame)
    k = cv2.waitKey(1)
    if k == 27:
        break
    if k == ord('r'):
        win, draw, lose = 0, 0, 0

cap.release()
cv2.destroyAllWindows()
