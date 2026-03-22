import cv2
import numpy as np
import mediapipe as mp
from scipy.signal import find_peaks
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

from evm import RealTimeEVM
from signal_utils import bandpass_filter

class HealthMonitorRPPG:
    def __init__(self):
        base_options = python.BaseOptions(model_asset_path='face_landmarker.task')
        options = vision.FaceLandmarkerOptions(
            base_options=base_options,
            num_faces=1
        )
        self.detector = vision.FaceLandmarker.create_from_options(options)

        self.FOREHEAD_INDICES = [10,109,67,103,54,104,68,71,139,108,151,337,299,333,297,338]
        self.LEFT_CHEEK_INDICES = [118,119,100,126,209,49,50,205,207,214,212,210,211,32,208,199]
        self.RIGHT_CHEEK_INDICES = [347,348,329,355,429,279,280,425,427,434,432,430,431,262,428,419]

        self.rgb_signals = []
        self.fps_estimate = 30
        self.evm = RealTimeEVM(alpha=10, fps=30)

    def detect_face(self, frame):
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result = self.detector.detect(mp_image)
        if result.face_landmarks:
            return result.face_landmarks[0]
        return None

    def extract_roi(self, frame, landmarks):
        ih, iw, _ = frame.shape
        points = np.array([(int(l.x*iw), int(l.y*ih)) for l in landmarks])
        mask = np.zeros((ih, iw), dtype=np.uint8)

        forehead = cv2.convexHull(points[self.FOREHEAD_INDICES])
        left = cv2.convexHull(points[self.LEFT_CHEEK_INDICES])
        right = cv2.convexHull(points[self.RIGHT_CHEEK_INDICES])

        cv2.fillPoly(mask, [forehead], 255)
        cv2.fillPoly(mask, [left], 255)
        cv2.fillPoly(mask, [right], 255)
        return mask

    def extract_signal(self, frame, mask):
        if np.sum(mask) == 0:
            return (0, 0, 0)
        mean = cv2.mean(frame, mask=mask)[:3]
        return mean[::-1]

    def process_frame(self, frame):
        landmarks = self.detect_face(frame)
        magnified = self.evm.process(frame)

        if landmarks is None:
            return magnified, None, (0,0,0), 0, 0, False

        mask = self.extract_roi(magnified, landmarks)
        rgb = self.extract_signal(magnified, mask)

        self.rgb_signals.append(rgb)
        if len(self.rgb_signals) > 300:
            self.rgb_signals.pop(0)

        hr_bpm = 0
        rr = 0

        if len(self.rgb_signals) > self.fps_estimate * 5:
            g_signal = np.array([x[1] for x in self.rgb_signals])
            g_signal = g_signal - np.mean(g_signal)
            filtered = bandpass_filter(g_signal, 0.8, 3, self.fps_estimate)
            peaks, _ = find_peaks(filtered, distance=self.fps_estimate/2)
            duration = len(g_signal) / self.fps_estimate
            bpm = (len(peaks) / duration) * 60
            if 40 < bpm < 180:
                hr_bpm = bpm

        if len(self.rgb_signals) > self.fps_estimate * 10:
            r_signal = np.array([x[0] for x in self.rgb_signals])
            r_signal = r_signal - np.mean(r_signal)
            filtered = bandpass_filter(r_signal, 0.1, 0.5, self.fps_estimate)
            peaks, _ = find_peaks(filtered, distance=self.fps_estimate*2)
            duration = len(r_signal) / self.fps_estimate
            rr_val = (len(peaks) / duration) * 60
            if 8 < rr_val < 30:
                rr = rr_val

        return magnified, mask, rgb, hr_bpm, rr, False
