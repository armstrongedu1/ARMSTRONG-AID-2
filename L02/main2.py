import cv2
import numpy as np

colors = [('Red', 0, 30, (0, 0, 255)),
          ('Yellow', 31, 60, (0, 255, 255)),
          ('Green', 61, 90, (0, 255, 0)),
          ('Cyan', 91, 120, (255, 255, 0)),
          ('Blue', 121, 150, (255, 0, 0)),
          ('Magenta', 151, 180, (255, 0, 255))]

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

    for color in colors:
        lower = np.array([color[1], 128, 128])
        upper = np.array([color[2], 255, 255])

        mask = cv2.inRange(hsv, lower, upper)

        contours = cv2.findContours(mask, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)[0]

        for contour in contours:
            area = cv2.contourArea(contour)
            if area > 3000:
                x, y, w, h = cv2.boundingRect(contour)
                cv2.rectangle(frame, (x, y), (x + w, y + h), color[3], 2)
                cv2.putText(frame, color[0], (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 1, color[3])
    # end

    cv2.imshow('Multiple Color Detection', frame)

    if cv2.waitKey(1) == 27:
        break

cap.release()
cv2.destroyAllWindows()
