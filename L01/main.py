import cv2

cap = cv2.VideoCapture(0)

while True:
    # capture frame from camera
    frame = cap.read()[1]  # [success,frame] 0 return (true or false) if capture frame success or not / 1 to return frame
    frame = cv2.flip(frame, 1)  # 0 for vertical flipping / 1 for horizontal flipping

    # Display the resulting frame
    cv2.imshow('Preview', frame)  # preview frame

    # Waits for a user input to quit the application from "esc" button on keyboard
    if cv2.waitKey(1) == 27:  # wait 1 millisecond / 27 is ASCII code for "esc" button
        break

# When everything done, release the capture
cap.release()
cv2.destroyAllWindows()
