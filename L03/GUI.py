import cv2


def create_slider(lower, upper, default, slider_id, root):
    cv2.createTrackbar(slider_id, root, lower, upper, lambda x: x)
    cv2.setTrackbarPos(slider_id, root, default)
    return slider_id


def get_slider(slider_id, root):
    return cv2.getTrackbarPos(slider_id, root)


def set_slider(slider_id, value, root):
    cv2.setTrackbarPos(slider_id, root, value)
