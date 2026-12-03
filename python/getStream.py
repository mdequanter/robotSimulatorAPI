# pip install opencv-python requests
import cv2, requests
API = "https://robotics.dinno.be/api/index.php"
SESSION = "YGR48R"

cam = cv2.VideoCapture(API + "?r=mjpeg&session=" + SESSION + "&fps=10&width=640")
while True:
    ok, img = cam.read()                      # BGR, 640 x 480
    if not ok:
        break
    # ... your image processing: decide how to drive
    requests.post(API + "?r=command&session=" + SESSION,
                  json={"action": {"drive": {"fwd": 0.3, "turn": 0.0}}})
    cv2.imshow("robot", img)
    if cv2.waitKey(1) == 27:                  # Esc
        break
requests.post(API + "?r=command&session=" + SESSION, json={"action": {"drive": None}})