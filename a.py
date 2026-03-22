import cv2
import numpy as np
from scipy.signal import find_peaks

# Load face detection model
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

cap = cv2.VideoCapture(0)

signal = []
fps = 30

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame,1)
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    faces = face_cascade.detectMultiScale(gray, 1.3, 5)

    for (x,y,w,h) in faces:

        # Forehead region (better signal)
        roi = frame[y:y+int(h*0.2), x:x+w]

        green_channel = roi[:,:,1]
        avg_color = np.mean(green_channel)

        signal.append(avg_color)

        if len(signal) > 300:
            signal.pop(0)

        if len(signal) > fps*5:

            data = np.array(signal)
            data = data - np.mean(data)

            peaks,_ = find_peaks(data, distance=fps/2)

            bpm = (len(peaks) / 5) * 60

            cv2.putText(frame,f"Heart Rate: {int(bpm)} BPM",
                        (30,40),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        1,
                        (0,255,0),
                        2)

        cv2.rectangle(frame,(x,y),(x+w,y+h),(0,255,0),2)

    cv2.imshow("Vital Detection", frame)

    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()
