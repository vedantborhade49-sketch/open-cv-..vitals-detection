import cv2
import numpy as np
from scipy.signal import find_peaks, butter, filtfilt

# Bandpass filter
def bandpass_filter(signal, low, high, fs, order=3):
    nyq = 0.5 * fs
    low = low / nyq
    high = high / nyq
    b, a = butter(order, [low, high], btype='band')
    return filtfilt(b, a, signal)

# Load face detector
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades +
                                      'haarcascade_frontalface_default.xml')

cap = cv2.VideoCapture(0)

signal = []
breath_signal = []

fps = 30

while True:

    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame,1)
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    faces = face_cascade.detectMultiScale(gray,1.3,5)

    for (x,y,w,h) in faces:

        # -----------------
        # HEART RATE REGION
        # -----------------

        forehead = frame[y:y+int(h*0.2), x:x+w]
        green = forehead[:,:,1]

        avg_green = np.mean(green)
        signal.append(avg_green)

        if len(signal) > 300:
            signal.pop(0)

        # -----------------
        # RESPIRATION REGION
        # -----------------

        chest_y1 = y + h
        chest_y2 = y + h + int(h*1.2)

        chest = gray[chest_y1:chest_y2, x:x+w]

        if chest.size > 0:
            motion = np.mean(chest)
            breath_signal.append(motion)

        if len(breath_signal) > 300:
            breath_signal.pop(0)

        # -----------------
        # HEART RATE CALC
        # -----------------

        if len(signal) >= fps*5:

            data = np.array(signal)
            data = data - np.mean(data)

            filtered = bandpass_filter(data,0.8,3,fps)

            peaks,_ = find_peaks(filtered,distance=fps/2)

            duration = len(signal) / fps
            bpm = (len(peaks)/duration)*60

            if 40 < bpm < 180:
                cv2.putText(frame,
                            f"Heart Rate: {int(bpm)} BPM",
                            (30,40),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            1,
                            (0,255,0),
                            2)

        # -----------------
        # RESPIRATION RATE
        # -----------------

        if len(breath_signal) >= fps*10:

            data = np.array(breath_signal)
            data = data - np.mean(data)

            filtered = bandpass_filter(data,0.1,0.5,fps)

            peaks,_ = find_peaks(filtered,distance=fps*2)

            duration = len(breath_signal) / fps
            breaths = (len(peaks)/duration)*60

            if 8 < breaths < 30:
                cv2.putText(frame,
                            f"Respiration: {int(breaths)} /min",
                            (30,80),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            1,
                            (255,0,0),
                            2)

        # Draw face box
        cv2.rectangle(frame,(x,y),(x+w,y+h),(0,255,0),2)

    cv2.imshow("Vitals Remote Monitor",frame)

    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()