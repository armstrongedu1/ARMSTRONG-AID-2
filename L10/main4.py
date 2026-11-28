import cv2
import mediapipe as mp
import cvzone
import math

mp_holistic = mp.solutions.holistic
holistic = mp_holistic.Holistic()

mp_drawing = mp.solutions.drawing_utils
mp_style = mp.solutions.drawing_styles

face_img = cv2.imread('face.png', cv2.IMREAD_UNCHANGED)
glasses_img = cv2.imread('glasses.png', cv2.IMREAD_UNCHANGED)
body_img = cv2.imread('body.png', cv2.IMREAD_UNCHANGED)


def overlay(back_img, front_img, landmarks_list, between_points, size_scale=1, width_scale=1, height_scale=1, shifting_x=0, shifting_y=0):
    # resize for front img
    p1 = (landmarks_list[between_points[0]][0], landmarks_list[between_points[0]][1])
    p2 = (landmarks_list[between_points[1]][0], landmarks_list[between_points[1]][1])
    dist = int(math.dist(p1, p2) * size_scale) + 1
    front = cv2.resize(front_img.copy(), (int(dist * width_scale) + 1, int(dist * height_scale) + 1))

    # Determine location of front img
    bh, bw, _ = back_img.shape
    fh, fw, _ = front.shape
    x = int((p1[0] + p2[0]) / 2 - (fw / 2)) + shifting_x
    y = int((p1[1] + p2[1]) / 2 - (fh / 2)) + shifting_y

    if (x >= 0) and (y >= 0) and (x + fw <= bw) and (y + fh <= bh):
        return cvzone.overlayPNG(back_img, front, [x, y])
    else:
        return back_img


cap = cv2.VideoCapture(0)
while True:
    frame = cap.read()[1]
    frame = cv2.flip(frame, 1)

    h, w, _ = frame.shape

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    processing = holistic.process(rgb)

    pose_landmarks = []
    face_landmarks = []
    right_hand_landmarks = []
    left_hand_landmarks = []

    if processing.pose_landmarks:
        for landmark in processing.pose_landmarks.landmark:
            pose_landmarks.append([int(landmark.x * w), int(landmark.y * h)])

        frame = overlay(frame, body_img, pose_landmarks, (12, 23), height_scale=1.25, width_scale=0.7, shifting_x=15, shifting_y=-10)
        frame = overlay(frame, face_img, pose_landmarks, (3, 6), size_scale=4, height_scale=1.25, shifting_x=10)
        frame = overlay(frame, glasses_img, pose_landmarks, (3, 6), size_scale=2, width_scale=1.9, height_scale=1.25)

        cv2.line(frame, (pose_landmarks[11][0], pose_landmarks[11][1]), (pose_landmarks[13][0], pose_landmarks[13][1]), (255, 0, 255), 30)
        cv2.line(frame, (pose_landmarks[13][0], pose_landmarks[13][1]), (pose_landmarks[15][0], pose_landmarks[15][1]), (255, 0, 255), 25)

        cv2.line(frame, (pose_landmarks[12][0], pose_landmarks[12][1]), (pose_landmarks[14][0], pose_landmarks[14][1]), (255, 0, 255), 30)
        cv2.line(frame, (pose_landmarks[14][0], pose_landmarks[14][1]), (pose_landmarks[16][0], pose_landmarks[16][1]), (255, 0, 255), 25)

        cv2.circle(frame, (pose_landmarks[19][0], pose_landmarks[19][1]), 40, (0, 0, 255), -1)
        cv2.circle(frame, (pose_landmarks[20][0], pose_landmarks[20][1]), 40, (0, 0, 255), -1)

        cv2.line(frame, (pose_landmarks[23][0], pose_landmarks[23][1]), (pose_landmarks[25][0], pose_landmarks[25][1]), (0, 255, 0), 40)
        cv2.line(frame, (pose_landmarks[25][0], pose_landmarks[25][1]), (pose_landmarks[27][0], pose_landmarks[27][1]), (0, 255, 0), 35)

        cv2.line(frame, (pose_landmarks[24][0], pose_landmarks[24][1]), (pose_landmarks[26][0], pose_landmarks[26][1]), (0, 255, 0), 40)
        cv2.line(frame, (pose_landmarks[26][0], pose_landmarks[26][1]), (pose_landmarks[28][0], pose_landmarks[28][1]), (0, 255, 0), 35)

        cv2.rectangle(frame, (pose_landmarks[27][0], pose_landmarks[27][1]), (pose_landmarks[31][0], pose_landmarks[31][1]), (255, 255, 0), -1)
        cv2.rectangle(frame, (pose_landmarks[28][0], pose_landmarks[28][1]), (pose_landmarks[32][0], pose_landmarks[32][1]), (255, 255, 0), -1)

    if processing.face_landmarks:
        for landmark in processing.face_landmarks.landmark:
            face_landmarks.append([int(landmark.x * w), int(landmark.y * h)])

    if processing.right_hand_landmarks:
        for landmark in processing.right_hand_landmarks.landmark:
            right_hand_landmarks.append([int(landmark.x * w), int(landmark.y * h)])

    if processing.left_hand_landmarks:
        for landmark in processing.left_hand_landmarks.landmark:
            left_hand_landmarks.append([int(landmark.x * w), int(landmark.y * h)])

    cv2.imshow('2D Augmented Reality', frame)
    if cv2.waitKey(1) == 27:
        break

cap.release()
cv2.destroyAllWindows()
