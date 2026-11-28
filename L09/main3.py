import cv2
import mediapipe as mp
import numpy as np

mp_selfie_segmentation = mp.solutions.selfie_segmentation
selfie_segmentation = mp_selfie_segmentation.SelfieSegmentation()

background = cv2.imread('bg.png')  # (0,255,0) green
background = cv2.resize(background, (640, 480))

cap = cv2.VideoCapture(0)
while True:
    frame = cap.read()[1]
    frame = cv2.flip(frame, 1)

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    processing = selfie_segmentation.process(rgb)

    condition = np.stack((processing.segmentation_mask,), axis=-1) > 0.5

    frame = np.where(condition, frame, background)

    cv2.imshow('Selfie Segmentation', frame)
    if cv2.waitKey(1) == 27:
        break

cap.release()
cv2.destroyAllWindows()
