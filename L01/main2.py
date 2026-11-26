import cv2

cap = cv2.VideoCapture(0)
while True:
    frame = cap.read()[1]
    frame = cv2.flip(frame, 1)

    # start code (edge detection)
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)  # convert frame from BGR to Gray
    blur = cv2.GaussianBlur(gray, (3, 3), 0)  # image, kernel size, standard deviation (mathematical concept)
    edges = cv2.Canny(blur, 50, 75)  # get edges using equation take 2 var (lower threshold, upper threshold)
    cv2.imshow('Edge', edges)
    # end code

    cv2.imshow('Preview', frame)

    if cv2.waitKey(1) == 27:
        break

cap.release()
cv2.destroyAllWindows()
