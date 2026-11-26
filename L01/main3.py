import cv2

cap = cv2.VideoCapture(0)
while True:
    frame = cap.read()[1]
    frame = cv2.flip(frame, 1)

    # start code (edge detection)
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)  # convert frame from BGR to Gray
    mask = cv2.threshold(gray, 100, 255, cv2.THRESH_BINARY)[1]  # detect contours from 100 to 255 (masking)
    contours = cv2.findContours(mask, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)[0]  # define contours (mask,contour retrieval mode,Contour approximation method)
    contours = cv2.drawContours(frame.copy(), contours, -1, (0, 255, 0))  # draw on copy of frame, -1 to draw all contours, color
    cv2.imshow('Contours', contours)
    # end code

    cv2.imshow('Preview', frame)

    if cv2.waitKey(1) == 27:
        break

cap.release()
cv2.destroyAllWindows()
