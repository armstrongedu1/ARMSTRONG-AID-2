import cv2
import numpy as np
from GUI import *

root = 'Real Time Color Detector'
cv2.namedWindow(root)

sliders = [
    create_slider(0, 180, 90, 'H Color', root)
]


def mouse_click(event, x, y, _, frame):
    if event == cv2.EVENT_LBUTTONUP:
        h_color = frame[y, x].tolist()[0]
        set_slider('H Color', h_color, root)


"""
Red falls between 0 and 30 degrees.
Yellow falls between 31 and 60 degrees.
Green falls between 61–90 degrees.
Cyan falls between 91–120 degrees.
Blue falls between 121–150 degrees.
Magenta falls between 151–180 degrees.
"""

cap = cv2.VideoCapture(0)

while True:
    frame = cap.read()[1]
    frame = cv2.flip(frame, 1)

    # start color detection
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

    cv2.setMouseCallback(root, mouse_click, hsv)
    h_color = get_slider('H Color', root)

    lower = np.array([h_color - 15, 16, 16])
    upper = np.array([h_color + 15, 240, 240])

    mask = cv2.inRange(hsv, lower, upper)

    contours = cv2.findContours(mask, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)[0]

    for contour in contours:
        area = cv2.contourArea(contour)
        if area > 3000:
            x, y, w, h = cv2.boundingRect(contour)
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 0, 0), 2)
            cv2.putText(frame, "Color", (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 0))
    # end

    cv2.imshow(root, frame)

    if cv2.waitKey(1) == 27:
        break

cap.release()
cv2.destroyAllWindows()
