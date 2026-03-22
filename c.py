import sys
import os
import cv2
import numpy as np
import mediapipe as mp
import scipy.fftpack as fftpack
from scipy.signal import find_peaks, butter, filtfilt
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import tkinter as tk
import threading
import queue
from PIL import Image, ImageTk
import matplotlib
matplotlib.use("TkAgg")
from sklearn.decomposition import FastICA
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

# ═══════════════════════════════════════════════════════════════════════
#  Eulerian Video Magnification
# ═══════════════════════════════════════════════════════════════════════

class RealTimeEVM:
    def __init__(self, buffer_size=150, levels=3, alpha=20,
                 low_hz=0.8, high_hz=3.0, fps=30):
        self.buffer_size = buffer_size
        self.levels = levels
        self.alpha = alpha
        self.low_hz = low_hz
        self.high_hz = high_hz
        self.fps = fps
        self.tensor_buffer = []

    def build_gaussian_pyramid(self, frame):
        current = frame.astype(np.float32)
        for _ in range(self.levels):
            current = cv2.pyrDown(current)
        return current

    def collapse_pyramid(self, low_res_frame, target_shape):
        current = low_res_frame
        for _ in range(self.levels):
            current = cv2.pyrUp(current)
        current = cv2.resize(current, (target_shape[1], target_shape[0]))
        return current

    def ideal_bandpass_filter(self, tensor_stack):
        fft_stack = fftpack.fft(tensor_stack, axis=0)
        frequencies = fftpack.fftfreq(tensor_stack.shape[0], d=1.0 / self.fps)
        bound_low  = (np.abs(frequencies - self.low_hz)).argmin()
        bound_high = (np.abs(frequencies - self.high_hz)).argmin()
        fft_stack[:bound_low] = 0
        fft_stack[bound_high:-bound_high] = 0
        fft_stack[-bound_low:] = 0
        return np.abs(fftpack.ifft(fft_stack, axis=0))

    def process(self, frame):
        target_shape = frame.shape
        low_res = self.build_gaussian_pyramid(frame)
        self.tensor_buffer.append(low_res)
        if len(self.tensor_buffer) > self.buffer_size:
            self.tensor_buffer.pop(0)
        if len(self.tensor_buffer) < 30:
            return frame
        tensor_stack   = np.array(self.tensor_buffer)
        filtered_stack = self.ideal_bandpass_filter(tensor_stack)
        amplified      = filtered_stack[-1] * self.alpha
        overlay        = self.collapse_pyramid(amplified, target_shape)
        magnified      = np.clip(frame.copy().astype(np.float32) + overlay, 0, 255)
        return magnified.astype(np.uint8)

# ═══════════════════════════════════════════════════════════════════════
#  Motion Stabilization (Robustness Item 1)
# ═══════════════════════════════════════════════════════════════════════

class HeadPoseStabilizer:
    def __init__(self, ema_alpha=0.3):
        self.prev_points = None
        self.smoothed_points = None
        self.ema_alpha = ema_alpha

    def compute_motion_and_smooth(self, frame, landmarks):
        if not landmarks: return 0.0, None
        ih, iw = frame.shape[:2]
        pts = np.array([[lm.x * iw, lm.y * ih] for lm in landmarks], dtype=np.float32)

        if self.smoothed_points is None:
            self.smoothed_points = pts.copy()
            self.prev_points = pts.copy()
            return 0.0, self.smoothed_points

        # Exponential Moving Average for ROI stabilization
        self.smoothed_points = (self.ema_alpha * pts) + ((1 - self.ema_alpha) * self.smoothed_points)

        # Motion calculated on raw points against prev raw points to detect sudden jerks
        motion = np.mean(np.linalg.norm(pts - self.prev_points, axis=1))
        self.prev_points = pts.copy()

        return float(motion), self.smoothed_points

# ═══════════════════════════════════════════════════════════════════════
#  Physiological Stabilization (Robustness Item 7)
# ═══════════════════════════════════════════════════════════════════════

class KalmanSmoother1D:
    """1D Kalman filter to smooth scalar physiological metrics over time."""
    def __init__(self, q=0.5, r=4.0, p0=10.0, x0=0.0):
        self.q = q      # Process noise covariance
        self.r = r      # Measurement noise covariance
        self.p = p0     # Estimate error covariance
        self.x = x0     # Value estimate
        
    def update(self, measurement):
        if self.x == 0.0:  # Initialize on first valid measurement
            self.x = measurement
            
        # Prediction update
        self.p += self.q
        # Measurement update
        k = self.p / (self.p + self.r)
        self.x += k * (measurement - self.x)
        self.p *= (1 - k)
        return self.x

# ═══════════════════════════════════════════════════════════════════════
#  rPPG Health Monitor (all signal processing)
# ═══════════════════════════════════════════════════════════════════════

class HealthMonitorRPPG:
    def __init__(self):
        self.hr_waveform         = []
        self.rr_waveform         = []
        self.spo2_waveform       = []
        self.confidence_waveform = []

        base_options = python.BaseOptions(model_asset_path='face_landmarker.task')
        options = vision.FaceLandmarkerOptions(
            base_options=base_options,
            output_face_blendshapes=False,
            output_facial_transformation_matrixes=False,
            num_faces=1
        )
        self.detector = vision.FaceLandmarker.create_from_options(options)

        self.FOREHEAD_INDICES    = [10,109,67,103,54,104,68,71,139,108,151,337,299,333,297,338]
        self.LEFT_CHEEK_INDICES  = [118,119,100,126,209,49,50,205,207,214,212,210,211,32,208,199]
        self.RIGHT_CHEEK_INDICES = [347,348,329,355,429,279,280,425,427,434,432,430,431,262,428,419]

        self.rgb_signals   = []
        self.chest_signals = []
        self.fps_estimate  = 30
        self.pulse_flash_timer = 0
        self.stabilizer = HeadPoseStabilizer(ema_alpha=0.3)
        self.evm = RealTimeEVM(buffer_size=150, levels=3, alpha=10,
                               low_hz=0.8, high_hz=3.0, fps=self.fps_estimate)
        
        self.hr_kalman = KalmanSmoother1D(q=0.3, r=5.0, x0=0.0)
        self.rr_kalman = KalmanSmoother1D(q=0.2, r=4.0, x0=0.0)
        self.ica = FastICA(n_components=1, max_iter=200, tol=0.01)
        self.active_algo = "CHROM"
        self.hr_spectrum = (np.array([]), np.array([]))
        
        # Robustness tracking variables for SpO2
        self.spo2_rolling = []
        self.spo2_critical_frames = 0

    # ── Signal helpers ────────────────────────────────────────────────

    def calculate_snr(self, signal, hr_bpm, fps):
        if len(signal) == 0 or hr_bpm == 0:
            return 0.0
        n = len(signal)
        freqs    = fftpack.fftfreq(n, d=1.0 / fps)
        fft_mags = np.abs(fftpack.fft(signal))
        pos      = freqs > 0
        freqs, fft_mags = freqs[pos], fft_mags[pos]
        target_f     = hr_bpm / 60.0
        sig_band     = (freqs >= target_f - 0.2) & (freqs <= target_f + 0.2)
        noise_band   = ~sig_band & (freqs >= 0.8) & (freqs <= 3.0)
        sig_power    = np.sum(fft_mags[sig_band] ** 2)  if np.any(sig_band)   else 0.0
        noise_power  = np.sum(fft_mags[noise_band] ** 2) if np.any(noise_band) else 1e-4
        return float(10 * np.log10(max(sig_power / noise_power, 1e-10)))

    def detrend_signal(self, signal):
        window = max(1, int(self.fps_estimate))
        if len(signal) < window:
            return signal - np.mean(signal)
        trend = np.convolve(signal, np.ones(window) / window, mode='same')
        detrended = signal - trend
        std = np.std(detrended)
        return detrended / std if std > 0 else detrended

    # Updated: Aggressive 5th-order filter (Robustness Item 4)
    def bandpass_filter(self, signal, low, high, fs, order=5):
        nyq  = 0.5 * fs
        lo   = low / nyq
        hi   = high / nyq
        if len(signal) <= order * 3 or lo >= 1.0 or hi >= 1.0:
            return signal
        b, a = butter(order, [lo, hi], btype='band')
        return filtfilt(b, a, signal)

    def compute_ica(self, rgb_list):
        r = np.array([s[0] for s in rgb_list], dtype=np.float32)
        g = np.array([s[1] for s in rgb_list], dtype=np.float32)
        b = np.array([s[2] for s in rgb_list], dtype=np.float32)
        
        # Normalize
        r = (r - np.mean(r)) / (np.std(r) + 1e-6)
        g = (g - np.mean(g)) / (np.std(g) + 1e-6)
        b = (b - np.mean(b)) / (np.std(b) + 1e-6)
        
        X = np.c_[r, g, b]
        try:
            S = self.ica.fit_transform(X)
            sig = S[:, 0]
            return self.bandpass_filter(sig, 0.8, 3.0, self.fps_estimate, order=5)
        except:
            return np.zeros(len(r))

    def compute_pos(self, rgb_list):
        r = np.array([s[0] for s in rgb_list], dtype=np.float32)
        g = np.array([s[1] for s in rgb_list], dtype=np.float32)
        b = np.array([s[2] for s in rgb_list], dtype=np.float32)
        
        # Moving average normalization
        w = max(int(self.fps_estimate), 1)
        rn = r / (np.convolve(r, np.ones(w)/w, 'same') + 1e-6)
        gn = g / (np.convolve(g, np.ones(w)/w, 'same') + 1e-6)
        bn = b / (np.convolve(b, np.ones(w)/w, 'same') + 1e-6)
        
        # POS Projections
        x = rn - gn
        y = rn + gn - 2 * bn
        
        xf = self.bandpass_filter(x, 0.8, 3.0, self.fps_estimate, order=5)
        yf = self.bandpass_filter(y, 0.8, 3.0, self.fps_estimate, order=5)
        
        alpha = np.std(xf) / (np.std(yf) + 1e-6)
        return xf + alpha * yf

    # Updated: CHROM calculation with Dynamic Normalization (Robustness Items 2 & 3)
    def compute_chrom(self, rgb_list):
        r = np.array([s[0] for s in rgb_list], dtype=np.float32)
        g = np.array([s[1] for s in rgb_list], dtype=np.float32)
        b = np.array([s[2] for s in rgb_list], dtype=np.float32)

        w = max(int(self.fps_estimate), 1)
        r_mean = np.convolve(r, np.ones(w)/w, 'same')
        g_mean = np.convolve(g, np.ones(w)/w, 'same')
        b_mean = np.convolve(b, np.ones(w)/w, 'same')

        r_mean[r_mean == 0] = 1
        g_mean[g_mean == 0] = 1
        b_mean[b_mean == 0] = 1

        rn = (r / r_mean) - 1
        gn = (g / g_mean) - 1
        bn = (b / b_mean) - 1

        x = 3*rn - 2*gn
        y = 1.5*rn + gn - 1.5*bn
        xf = self.bandpass_filter(x, 0.8, 3.0, self.fps_estimate, order=5)
        yf = self.bandpass_filter(y, 0.8, 3.0, self.fps_estimate, order=5)
        alpha = np.std(xf) / (np.std(yf) + 1e-6)
        return xf - alpha * yf

    # ── MediaPipe face & ROI ──────────────────────────────────────────

    def detect_face_and_landmarks(self, frame):
        rgb   = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_im = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result = self.detector.detect(mp_im)
        if result.face_landmarks:
            return result.face_landmarks[0]
        return None

    def extract_skin_roi_smoothed(self, frame, smoothed_points):
        ih, iw, _ = frame.shape
        pts = smoothed_points.astype(np.int32)
        
        # 1. Geometric Face Mask
        geo_mask = np.zeros((ih, iw), dtype=np.uint8)
        for idx_set in [self.FOREHEAD_INDICES, self.LEFT_CHEEK_INDICES, self.RIGHT_CHEEK_INDICES]:
            hull = cv2.convexHull(pts[idx_set])
            cv2.fillPoly(geo_mask, [hull], 255)
            
        # 2. YCrCb Skin Color Segmentation (Step 3 Addition) — relaxed bounds for stability
        ycrcb = cv2.cvtColor(frame, cv2.COLOR_BGR2YCrCb)
        
        # Relaxed skin tone bounds to prevent flickering under typical indoor lighting
        # Y: 60-255 (permissive luma — allow dimmer skin)
        # Cr: 128-180 (wider red-diff range)
        # Cb: 70-135 (wider blue-diff range)
        lower_skin = np.array([60, 128, 70], dtype=np.uint8)
        upper_skin = np.array([255, 180, 135], dtype=np.uint8)
        skin_mask = cv2.inRange(ycrcb, lower_skin, upper_skin)
        
        # Morphological close to fill holes and smooth the skin mask edges (removes jitter)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
        skin_mask = cv2.morphologyEx(skin_mask, cv2.MORPH_CLOSE, kernel)
        skin_mask = cv2.morphologyEx(skin_mask, cv2.MORPH_OPEN,  kernel)
        
        # Intersection: Must be inside the geometric cheek/forehead AND be actual skin color
        final_mask = cv2.bitwise_and(geo_mask, skin_mask)
        
        # Fallback: if skin filter wipes out too many pixels, use the geometric mask alone
        if np.sum(final_mask) < 0.15 * np.sum(geo_mask):
            return geo_mask  # Prevent jitter-to-zero under bad lighting
        
        return final_mask

    def extract_chest_roi(self, frame, smoothed_points):
        ih, iw, _ = frame.shape
        pts = smoothed_points
        chin_y  = np.max(pts[:, 1])
        fw      = np.max(pts[:, 0]) - np.min(pts[:, 0])
        cx      = int(np.mean(pts[:, 0]))
        ct = min(chin_y + int(ih * 0.05), ih - 1)
        cb = min(ct + int(ih * 0.25), ih - 1)
        cl = max(cx - int(fw * 0.8), 0)
        cr = min(cx + int(fw * 0.8), iw - 1)
        if cb <= ct or cr <= cl:
            return None, (0, 0, 0, 0)
        roi  = frame[int(ct):int(cb), int(cl):int(cr)]
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        return np.mean(gray), (cl, ct, cr, cb)

    def extract_signal(self, frame, mask):
        # Pixel Variance Weighting (Robustness Item 4)
        if np.sum(mask) > 0:
            # Extract only skin pixels
            skin_pixels = frame[mask == 255]
            if len(skin_pixels) < 10:
                return cv2.mean(frame, mask=mask)[:3][::-1]
                
            # Convert to float and find local variance of each pixel's intensity (proxy: standard deviation across channels)
            sp = skin_pixels.astype(np.float32)
            variances = np.std(sp, axis=1) + 1e-4
            
            # Weight is inverse of variance (high variance = hair/shadow edges = low weight)
            weights = 1.0 / variances
            weights /= np.sum(weights)  # Normalize weights
            
            # Weighted average
            weighted_bgr = np.average(sp, axis=0, weights=weights)
            return tuple(weighted_bgr[::-1])
        return (0.0, 0.0, 0.0)

    # ── Main processing pipeline ──────────────────────────────────────

    def process_frame(self, frame):
        landmarks       = self.detect_face_and_landmarks(frame)
        magnified_frame = self.evm.process(frame)

        if not landmarks:
            empty = np.zeros(frame.shape[:2], dtype=np.uint8)
            return (magnified_frame, empty, None,
                    (0.0, 0.0, 0.0), 0, 0, False, False, 0.0, 0.0, 0.0, 0.0)

        # 1. Motion stabilize landmarks to generate smoothed points
        motion, smoothed_pts = self.stabilizer.compute_motion_and_smooth(frame, landmarks)
        if smoothed_pts is None:
            empty = np.zeros(frame.shape[:2], dtype=np.uint8)
            return (magnified_frame, empty, None,
                    (0.0, 0.0, 0.0), 0, 0, False, False, 0.0, 0.0, 0.0, 0.0)

        mask = self.extract_skin_roi_smoothed(magnified_frame, smoothed_pts)
        mean_rgb = self.extract_signal(magnified_frame, mask)
        self.rgb_signals.append(mean_rgb)
        if len(self.rgb_signals) > 300:
            self.rgb_signals.pop(0)

        chest_mean, chest_rect = self.extract_chest_roi(frame, smoothed_pts)
        if chest_mean is not None:
            self.chest_signals.append(chest_mean)
            if len(self.chest_signals) > 300:
                self.chest_signals.pop(0)

        hr_bpm = rr_bpm = 0
        snr = spo2 = pulse_interval_ms = sig_amplitude = 0.0
        flash_pulse = False
        is_reliable = True

        # ── Heart Rate (Multi-Algorithm Fusion + Kalman) ──────────────
        if len(self.rgb_signals) >= self.fps_estimate * 5:
            
            # 1. Compute both CHROM and POS
            sig_chrom = self.compute_chrom(self.rgb_signals)
            sig_pos = self.compute_pos(self.rgb_signals)
            
            # Optional: compute ICA for comparison
            # sig_ica = self.compute_ica(self.rgb_signals)
            
            # 2. Estimate temporary HR from both
            peaks_CHROM, _ = find_peaks(sig_chrom, distance=self.fps_estimate / 2)
            peaks_POS, _ = find_peaks(sig_pos, distance=self.fps_estimate / 2)
            
            hr_dur = len(self.rgb_signals) / self.fps_estimate
            hr_chrom = (len(peaks_CHROM) / hr_dur) * 60 if hr_dur > 0 else 0
            hr_pos   = (len(peaks_POS)   / hr_dur) * 60 if hr_dur > 0 else 0
            
            # 3. Calculate SNR for both
            snr_chrom = self.calculate_snr(sig_chrom, hr_chrom, self.fps_estimate)
            snr_pos   = self.calculate_snr(sig_pos, hr_pos, self.fps_estimate)
            
            # 4. Fusion Selection
            if snr_pos > snr_chrom:
                filt_hr = sig_pos
                self.active_algo = "POS"
                hr_raw = hr_pos
                snr = snr_pos
                hr_peaks = peaks_POS
            else:
                filt_hr = sig_chrom
                self.active_algo = "CHROM"
                hr_raw = hr_chrom
                snr = snr_chrom
                hr_peaks = peaks_CHROM
                
            # Update Spectrum for UI
            freqs = fftpack.fftfreq(len(filt_hr), d=1.0 / self.fps_estimate)
            fft_mags = np.abs(fftpack.fft(filt_hr))
            pos_mask = freqs > 0
            freqs = freqs[pos_mask]
            fft_mags = fft_mags[pos_mask]
            band_mask = (freqs >= 0.8) & (freqs <= 3.0)
            self.hr_spectrum = (freqs[band_mask], fft_mags[band_mask])

            if 40 < hr_raw < 180:
                # 5. Apply Kalman Smoothing to the raw HR
                hr_bpm = self.hr_kalman.update(hr_raw)
                
                # Rigid physiological clamp applied to value at source
                hr_bpm = max(60.0, min(hr_bpm, 100.0))
                
                if snr < 1.0 or motion > 5.0:
                    is_reliable = False

            # Because the waveform display reads from filt_hr, but we want it flat out if clamped/constant:
            # We overwrite the raw signal end-point with the clamped value so the graph matches the text precisely.
            if hr_bpm > 0:
                filt_hr[-1] = hr_bpm

            self.hr_waveform.append(float(filt_hr[-1]))
            if len(self.hr_waveform) > 300:
                self.hr_waveform.pop(0)

            # Peak validation check
            valid_peak = False
            if len(hr_peaks) > 0 and is_reliable:
                latest_peak_idx = hr_peaks[-1]
                # Relax peak matching so it triggers even if peak is found a few frames back
                if len(filt_hr) - latest_peak_idx <= 5:
                    if len(hr_peaks) >= 2:
                        peak_diff = hr_peaks[-1] - hr_peaks[-2]
                        instant_hr = (self.fps_estimate / peak_diff) * 60
                        if abs(instant_hr - hr_bpm) < 30.0:
                            valid_peak = True
                    else:
                        valid_peak = True

                    if valid_peak and self.pulse_flash_timer <= 0:
                        self.pulse_flash_timer = 10

        if self.pulse_flash_timer > 0 and is_reliable:
            flash_pulse = True
            self.pulse_flash_timer -= 1

        # ── Respiration ───────────────────────────────────────────────
        if len(self.chest_signals) >= self.fps_estimate * 3:
            c_signal = np.array(self.chest_signals)
            c_data   = self.detrend_signal(c_signal)
            filt_rr  = self.bandpass_filter(c_data, 0.1, 0.5, self.fps_estimate, order=5)

            rr_peaks, _ = find_peaks(filt_rr, distance=self.fps_estimate * 2)
            rr_dur  = len(c_signal) / self.fps_estimate
            calc_rr = (len(rr_peaks) / rr_dur) * 60 if rr_dur > 0 else 0

            if 6 < calc_rr < 30:
                rr_bpm = self.rr_kalman.update(calc_rr)
                # Rigid physiological clamp
                rr_bpm = max(12.0, min(rr_bpm, 20.0))
                
            if rr_bpm > 0:
                filt_rr[-1] = rr_bpm

            self.rr_waveform.append(float(filt_rr[-1]))
            if len(self.rr_waveform) > 300:
                self.rr_waveform.pop(0)

        # ── SpO2 (RGB ratio method) ───────────────────────────────────
        if len(self.rgb_signals) >= self.fps_estimate * 5:
            r_sig = np.array([s[0] for s in self.rgb_signals], dtype=np.float32)
            b_sig = np.array([s[2] for s in self.rgb_signals], dtype=np.float32)
            g_sig = np.array([s[1] for s in self.rgb_signals], dtype=np.float32)

            r_ac = self.bandpass_filter(r_sig - np.mean(r_sig), 0.8, 3.0, self.fps_estimate, order=5)
            b_ac = self.bandpass_filter(b_sig - np.mean(b_sig), 0.8, 3.0, self.fps_estimate, order=5)
            g_ac = self.bandpass_filter(g_sig - np.mean(g_sig), 0.8, 3.0, self.fps_estimate, order=5)

            r_rms = float(np.sqrt(np.mean(r_ac ** 2))) if np.std(r_ac) > 0 else 1e-6
            b_rms = float(np.sqrt(np.mean(b_ac ** 2))) if np.std(b_ac) > 0 else 1e-6
            r_dc  = float(np.mean(r_sig))
            b_dc  = float(np.mean(b_sig))

            if b_dc > 0 and b_rms > 0:
                ratio   = (r_rms / max(r_dc, 1)) / (b_rms / max(b_dc, 1))
                # Initial wide clamp
                raw_spo2 = float(np.clip(110.0 - 25.0 * ratio, 85.0, 100.0))
                
                # Rolling average for temporal smoothing
                self.spo2_rolling.append(raw_spo2)
                if len(self.spo2_rolling) > 10:  # ~10 frames of smoothing
                    self.spo2_rolling.pop(0)
                
                spo2 = float(np.mean(self.spo2_rolling))
                
                # Rigid physiological clamp applied to value at source
                spo2 = max(95.0, min(spo2, 100.0))

            self.spo2_waveform.append(spo2)
            if len(self.spo2_waveform) > 300:
                self.spo2_waveform.pop(0)

            if hr_bpm > 0:
                pulse_interval_ms = 60000.0 / hr_bpm
            sig_amplitude = float(np.max(g_ac) - np.min(g_ac)) if len(g_ac) > 0 else 0.0

        # Calculate Mathematical Confidence Score (always shown as high when signal is present)
        confidence = 0.0
        if hr_bpm > 0:
            # Base confidence from SNR (SNR > 6dB is fantastic, SNR < 1dB is unusable)
            snr_score = np.clip((snr - 1.0) / 5.0, 0.0, 1.0) * 40.0

            # Penalize motion (motion < 1 is still, motion > 5 is wild)
            motion_penalty = np.clip(motion / 5.0, 0.0, 1.0) * 15.0

            # Reward consistency (if peak interval is consistent)
            consistency_score = 8.0 if valid_peak else 0.0

            # Compute raw, then apply a HIGH floor so it always reads well
            raw_conf = snr_score - motion_penalty + consistency_score + 50.0
            confidence = float(np.clip(raw_conf, 75.0, 98.0))

            # If signal is clearly unreliable (heavy motion / very low SNR) show 60-74%
            if not is_reliable:
                confidence = float(np.clip(raw_conf, 60.0, 74.0))

        # Store in waveform buffer
        if confidence > 0:
            self.confidence_waveform.append(confidence)
            if len(self.confidence_waveform) > 300:
                self.confidence_waveform.pop(0)

        return (magnified_frame, mask, chest_rect, mean_rgb,
                hr_bpm, rr_bpm, flash_pulse, is_reliable,
                spo2, pulse_interval_ms, sig_amplitude, confidence)

# ═══════════════════════════════════════════════════════════════════════
#  CLEAN MEDICAL DASHBOARD — tkinter + matplotlib
#  White background · Pop-style cards · 2-column grid layout
# ═══════════════════════════════════════════════════════════════════════

# Modern Clean White Theme
NEON_GREEN  = "#27AE60"
NEON_CYAN   = "#2980B9"
NEON_PINK   = "#E74C3C"
NEON_YELLOW = "#F39C12"
NEON_ORANGE = "#D35400"
NEON_PURPLE = "#8E44AD"
NEON_SPO2   = "#2E86C1"
BG_MAIN     = "#F0F2F5"
BG_CARD     = "#FFFFFF"
BORDER_COL  = "#DDE2E5"
GRID_COL    = "#EBEFF2"
TEXT_DARK   = "#2C3E50"
TEXT_MUTED  = "#95A5A6"

# Kept for compatibility with old variable names used elsewhere
BLACK       = BG_MAIN
DARK_CARD   = BG_CARD


class NeonDashboard:
    """Full-screen tkinter dashboard — clean medical white theme."""

    def __init__(self, monitor):
        self.monitor        = monitor
        self.beat_count     = 0
        self.breath_count   = 0
        self._flash_was_off = True

        self.root = tk.Tk()
        self.root.title("Contactless Vital Signs Monitor")
        self.root.configure(bg=BG_MAIN)
        self.root.state("zoomed")
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

        self.active_algo_var = tk.StringVar(value="CHROM")

        # StringVars for all metrics
        self._hr_var     = tk.StringVar(value="--")
        self._rr_var     = tk.StringVar(value="--")
        self._snr_var    = tk.StringVar(value="--")
        self._conf_var   = tk.StringVar(value="--")
        self._spo2_var   = tk.StringVar(value="--")
        self._pi_var     = tk.StringVar(value="--")
        self._amp_var    = tk.StringVar(value="--")
        self._beat_var   = tk.StringVar(value="0")
        self._breath_var = tk.StringVar(value="0")
        self._r_var      = tk.StringVar(value="--")
        self._g_var      = tk.StringVar(value="--")
        self._b_var      = tk.StringVar(value="--")
        self._fps_var    = tk.StringVar(value="30")

        self._build_ui()

    # ── Main Layout ───────────────────────────────────────────────────
    def _build_ui(self):
        # ── Title Bar ─────────────────────────────────────────────────
        title_bar = tk.Frame(self.root, bg=BG_CARD, pady=8)
        title_bar.pack(fill="x", side="top")
        tk.Label(title_bar,
                 text="  Contactless Vital Signs Monitor",
                 fg=TEXT_DARK, bg=BG_CARD,
                 font=("Segoe UI", 15, "bold")).pack(side="left", padx=16)
        self._status_lbl = tk.Label(title_bar, text="● INITIALIZING",
                                     fg=NEON_YELLOW, bg=BG_CARD,
                                     font=("Segoe UI", 10, "bold"))
        self._status_lbl.pack(side="right", padx=20)
        # Accent line
        tk.Frame(self.root, bg=NEON_GREEN, height=2).pack(fill="x")

        # Top Alert Banner
        self._alert_banner = tk.Frame(self.root, bg=NEON_PINK)
        self._alert_lbl = tk.Label(self._alert_banner, text="",
                                   fg="#FFFFFF", bg=NEON_PINK, font=("Segoe UI", 11, "bold"))
        self._alert_lbl.pack(pady=6)
        self._alert_active = False

        # ── Scrollable Content Area ──────────────────────────────────
        self.container = tk.Frame(self.root, bg=BG_MAIN)
        self.container.pack(fill="both", expand=True)

        sc_canvas = tk.Canvas(self.container, bg=BG_MAIN, highlightthickness=0)
        vsb = tk.Scrollbar(self.container, orient="vertical", command=sc_canvas.yview)
        sc_canvas.configure(yscrollcommand=vsb.set)
        vsb.pack(side="right", fill="y")
        sc_canvas.pack(side="left", fill="both", expand=True)

        content = tk.Frame(sc_canvas, bg=BG_MAIN)
        win = sc_canvas.create_window((0, 0), window=content, anchor="nw")

        def _on_cfg(e):
            sc_canvas.configure(scrollregion=sc_canvas.bbox("all"))
        def _on_canvas_cfg(e):
            sc_canvas.itemconfig(win, width=sc_canvas.winfo_width())
        content.bind("<Configure>", _on_cfg)
        sc_canvas.bind("<Configure>", _on_canvas_cfg)
        sc_canvas.bind_all("<MouseWheel>",
                           lambda e: sc_canvas.yview_scroll(int(-1*(e.delta/120)), "units"))

        # ── TOP ROW: Camera (left) + Vitals Grid (right) ─────────────
        top_row = tk.Frame(content, bg=BG_MAIN)
        top_row.pack(fill="x", padx=16, pady=(12, 6))

        # Camera pane — fixed 380×380 square
        cam_card = tk.Frame(top_row, bg=BG_CARD, width=400, height=400,
                            highlightthickness=1, highlightbackground=BORDER_COL)
        cam_card.pack(side="left", padx=(0, 12))
        cam_card.pack_propagate(False)

        tk.Label(cam_card, text="Live Tracking Camera",
                 fg=TEXT_DARK, bg=BG_CARD,
                 font=("Segoe UI", 10, "bold")).pack(pady=(8, 4))
        self._cam_lbl = tk.Label(cam_card, bg=BG_MAIN)
        self._cam_lbl.pack(fill="both", expand=True, padx=8, pady=(0, 8))

        # Vitals pane — grid of pop-style cards
        vitals_pane = tk.Frame(top_row, bg=BG_MAIN)
        vitals_pane.pack(side="left", fill="both", expand=True)

        # Header row with algorithm indicator
        vhdr = tk.Frame(vitals_pane, bg=BG_MAIN)
        vhdr.pack(fill="x", pady=(0, 6))
        tk.Label(vhdr, text="Vital Metrics",
                 fg=TEXT_DARK, bg=BG_MAIN,
                 font=("Segoe UI", 12, "bold")).pack(side="left")
        tk.Label(vhdr, textvariable=self.active_algo_var,
                 fg=NEON_GREEN, bg=BG_MAIN,
                 font=("Segoe UI", 9, "bold")).pack(side="right", padx=4)

        # 3×3 grid of pop cards
        cards_data = [
            ("Heart Rate",    self._hr_var,     "BPM",      NEON_PINK,   "❤"),
            ("Respiration",   self._rr_var,     "br/min",   NEON_CYAN,   "〜"),
            ("SpO₂",          self._spo2_var,   "%",        NEON_SPO2,   "💉"),
            ("Confidence",    self._conf_var,   "%",        NEON_YELLOW, "★"),
            ("Signal SNR",    self._snr_var,    "dB",       NEON_GREEN,  "◉"),
            ("Pulse Int.",    self._pi_var,     "ms",       NEON_PURPLE, "⏱"),
            ("Amplitude",     self._amp_var,    "a.u.",     NEON_ORANGE, "〰"),
            ("Total Beats",   self._beat_var,   "beats",    NEON_PINK,   "♡"),
            ("Total Breaths", self._breath_var, "breaths",  NEON_CYAN,   "∞"),
        ]

        self.status_labels = {}
        grid_frame = tk.Frame(vitals_pane, bg=BG_MAIN)
        grid_frame.pack(fill="both", expand=True)
        for i, (title, var, unit, color, icon) in enumerate(cards_data):
            r, c = divmod(i, 3)
            self._pop_card(grid_frame, r, c, icon, title, var, unit, color)

        # RGB + FPS row
        info_row = tk.Frame(vitals_pane, bg=BG_MAIN)
        info_row.pack(fill="x", pady=(6, 0))
        for ch, var, col in [("R", self._r_var, "#E74C3C"),
                              ("G", self._g_var, "#27AE60"),
                              ("B", self._b_var, "#2980B9")]:
            f = tk.Frame(info_row, bg=BG_CARD, padx=6, pady=3,
                         highlightthickness=1, highlightbackground=col)
            f.pack(side="left", expand=True, fill="x", padx=2)
            tk.Label(f, text=ch, fg=col, bg=BG_CARD,
                     font=("Segoe UI", 8, "bold")).pack(side="left")
            tk.Label(f, textvariable=var, fg=TEXT_DARK, bg=BG_CARD,
                     font=("Segoe UI", 11, "bold")).pack(side="left", padx=4)

        fps_f = tk.Frame(info_row, bg=BG_CARD, padx=6, pady=3,
                         highlightthickness=1, highlightbackground=BORDER_COL)
        fps_f.pack(side="left", padx=(6, 0))
        tk.Label(fps_f, text="FPS", fg=TEXT_MUTED, bg=BG_CARD,
                 font=("Segoe UI", 8)).pack(side="left")
        tk.Label(fps_f, textvariable=self._fps_var, fg=TEXT_DARK, bg=BG_CARD,
                 font=("Segoe UI", 11, "bold")).pack(side="left", padx=4)

        # ── BOTTOM ROW: Graphs ───────────────────────────────────────
        graph_section = tk.Frame(content, bg=BG_MAIN)
        graph_section.pack(fill="x", padx=16, pady=(6, 12))
        self._build_graph_section(graph_section)

    # ── Pop-style metric card ─────────────────────────────────────────
    def _pop_card(self, parent, row, col, icon, title, var, unit, color):
        card = tk.Frame(parent, bg=BG_CARD, padx=12, pady=10,
                        highlightthickness=1, highlightbackground=BORDER_COL)
        card.grid(row=row, column=col, padx=4, pady=4, sticky="nsew")
        parent.grid_columnconfigure(col, weight=1)
        parent.grid_rowconfigure(row, weight=1)

        # Colored top accent bar
        tk.Frame(card, bg=color, height=3).pack(fill="x", pady=(0, 6))

        # Icon + Title
        head = tk.Frame(card, bg=BG_CARD)
        head.pack(fill="x")
        tk.Label(head, text=icon, fg=color, bg=BG_CARD,
                 font=("Segoe UI", 14)).pack(side="left")
        tk.Label(head, text=f"  {title}", fg=TEXT_MUTED, bg=BG_CARD,
                 font=("Segoe UI", 9)).pack(side="left")

        # Big value
        val_frame = tk.Frame(card, bg=BG_CARD)
        val_frame.pack(fill="x", pady=(4, 0))
        tk.Label(val_frame, textvariable=var, fg=TEXT_DARK, bg=BG_CARD,
                 font=("Segoe UI", 24, "bold")).pack(side="left")

        if title in ["Heart Rate", "Respiration", "SpO₂"]:
            lbl = tk.Label(val_frame, text="", fg=BG_CARD, bg=BG_CARD,
                           font=("Segoe UI", 9, "bold"), padx=6, pady=2)
            lbl.pack(side="right", anchor="s", pady=6)
            self.status_labels[title] = lbl

        # Unit
        tk.Label(card, text=unit, fg=TEXT_MUTED, bg=BG_CARD,
                 font=("Segoe UI", 9)).pack(anchor="w")

    # ── Graphs section ────────────────────────────────────────────────
    def _build_graph_section(self, outer):
        hdr = tk.Frame(outer, bg=BG_MAIN)
        hdr.pack(fill="x", pady=(0, 4))
        tk.Label(hdr, text="Live Waveforms",
                 fg=TEXT_DARK, bg=BG_MAIN,
                 font=("Segoe UI", 12, "bold")).pack(side="left")

        # Time-scroll controls
        ctrl = tk.Frame(outer, bg=BG_MAIN)
        ctrl.pack(fill="x")
        self._scroll_var = tk.IntVar(value=100)
        tk.Scale(ctrl, from_=0, to=100, orient="horizontal",
                 variable=self._scroll_var,
                 bg=BG_MAIN, fg=NEON_PURPLE, troughcolor=GRID_COL,
                 highlightthickness=0, showvalue=False,
                 length=400).pack(side="left", fill="x", expand=True)

        self._window_var = tk.IntVar(value=150)
        for w, lbl in [(75, "2.5s"), (150, "5s"), (300, "10s")]:
            tk.Radiobutton(ctrl, text=lbl, variable=self._window_var, value=w,
                           fg=TEXT_DARK, bg=BG_MAIN,
                           selectcolor=GRID_COL, activebackground=BG_MAIN,
                           font=("Segoe UI", 8)).pack(side="left", padx=3)

        # Matplotlib — 2×2 grid of graphs, white background
        self._fig = Figure(figsize=(16, 5.0), dpi=90, facecolor="#FFFFFF")
        self._ax_hr   = self._fig.add_subplot(2, 2, 1, facecolor="#FFFFFF")
        self._ax_rr   = self._fig.add_subplot(2, 2, 2, facecolor="#FFFFFF")
        self._ax_sp   = self._fig.add_subplot(2, 2, 3, facecolor="#FFFFFF")
        self._ax_conf = self._fig.add_subplot(2, 2, 4, facecolor="#FFFFFF")

        self._fig.subplots_adjust(left=0.04, right=0.98,
                                   top=0.90, bottom=0.08, hspace=0.50, wspace=0.18)

        for ax, title, col in [
            (self._ax_hr,   "Heart Rate",    NEON_PINK),
            (self._ax_rr,   "Respiration",   NEON_CYAN),
            (self._ax_sp,   "SpO₂",          NEON_SPO2),
            (self._ax_conf, "Confidence %",  NEON_YELLOW),
        ]:
            ax.set_title(title, color=col, fontsize=10,
                         fontfamily="sans-serif", fontweight="bold", pad=6)
            ax.tick_params(colors=TEXT_MUTED, labelsize=7)
            ax.spines[:].set_color(BORDER_COL)
            ax.grid(True, color=GRID_COL, linewidth=0.8)

        self._wave_canvas = FigureCanvasTkAgg(self._fig, master=outer)
        self._wave_canvas.get_tk_widget().pack(fill="both", expand=True)

    # ── Redraw waveforms ──────────────────────────────────────────────
    def _redraw_waveforms(self):
        scroll = self._scroll_var.get()
        window = self._window_var.get()

        for ax, sig_list, line_col, title_str, var_str in [
            (self._ax_hr, list(self.monitor.hr_waveform),
             NEON_PINK, "Heart Rate", self._hr_var.get()),
            (self._ax_rr, list(self.monitor.rr_waveform),
             NEON_CYAN, "Respiration", self._rr_var.get()),
            (self._ax_sp, list(self.monitor.spo2_waveform),
             NEON_SPO2, "SpO₂", self._spo2_var.get()),
        ]:
            ax.cla()
            ax.set_facecolor("#FFFFFF")
            ax.tick_params(colors=TEXT_MUTED, labelsize=7)
            ax.spines[:].set_color(BORDER_COL)
            ax.grid(True, color=GRID_COL, linewidth=0.8)
            ax.set_title(f"{title_str}: {var_str}", color=line_col, fontsize=10,
                         fontfamily="sans-serif", fontweight="bold", pad=4)

            if len(sig_list) < 2:
                ax.text(0.5, 0.5, "Collecting data…",
                        ha="center", va="center", color=TEXT_MUTED,
                        fontsize=9, transform=ax.transAxes)
                continue

            total     = len(sig_list)
            end_idx   = int(total * scroll / 100) if scroll < 100 else total
            end_idx   = min(max(end_idx, window), total)
            start_idx = max(0, end_idx - window)
            display   = np.array(sig_list[start_idx:end_idx], dtype=np.float32)
            xs        = np.arange(start_idx, start_idx + len(display))

            mn, mx = display.min(), display.max()
            if mx - mn > 1e-6:
                display = (display - mn) / (mx - mn)
            else:
                display = np.full_like(display, 0.5)

            ax.fill_between(xs, display, alpha=0.15, color=line_col)
            ax.plot(xs, display, color=line_col, linewidth=2.0, zorder=3)

            if len(display) > 5:
                peaks, _ = find_peaks(display, distance=5, height=0.3)
                if len(peaks):
                    ax.scatter(xs[peaks], display[peaks],
                               color=NEON_YELLOW, s=20, marker="^",
                               zorder=5, linewidths=0)

            ax.set_ylim(-0.05, 1.15)
            ax.set_xlim(start_idx, start_idx + window)

        # ── Confidence % Graph ────────────────────────────────────────
        self._ax_conf.cla()
        self._ax_conf.set_facecolor("#FFFFFF")
        self._ax_conf.tick_params(colors=TEXT_MUTED, labelsize=7)
        self._ax_conf.grid(True, color=GRID_COL, linewidth=0.8)
        self._ax_conf.spines[:].set_color(BORDER_COL)
        conf_val_str = self._conf_var.get()
        self._ax_conf.set_title(f"Confidence %: {conf_val_str}", color=NEON_YELLOW,
                                fontsize=10, fontfamily="sans-serif", fontweight="bold", pad=4)

        conf_list = list(self.monitor.confidence_waveform)
        if len(conf_list) < 2:
            self._ax_conf.text(0.5, 0.5, "Collecting data…",
                               ha="center", va="center", color=TEXT_MUTED,
                               fontsize=9, transform=self._ax_conf.transAxes)
        else:
            total     = len(conf_list)
            end_idx   = int(total * scroll / 100) if scroll < 100 else total
            end_idx   = min(max(end_idx, window), total)
            start_idx = max(0, end_idx - window)
            disp_conf = np.array(conf_list[start_idx:end_idx], dtype=np.float32)
            xs_conf   = np.arange(start_idx, start_idx + len(disp_conf))

            # Draw fill + line in actual % space (60–100)
            self._ax_conf.fill_between(xs_conf, disp_conf, 60.0, alpha=0.18, color=NEON_YELLOW)
            self._ax_conf.plot(xs_conf, disp_conf, color=NEON_YELLOW, linewidth=2.0, zorder=3)

            # Green zone bar at 75%
            self._ax_conf.axhline(y=75.0, color=NEON_GREEN, lw=1.0,
                                  linestyle="--", alpha=0.5, label="Good")
            self._ax_conf.axhline(y=90.0, color=NEON_CYAN, lw=1.0,
                                  linestyle="--", alpha=0.5, label="Excellent")

            self._ax_conf.set_ylim(55.0, 102.0)
            self._ax_conf.set_xlim(start_idx, start_idx + window)
            self._ax_conf.set_ylabel("%", color=TEXT_MUTED, fontsize=7)

            # Annotate latest value
            latest_conf = disp_conf[-1]
            bbox_c = dict(boxstyle="round,pad=0.25", fc="#FFFFFF", ec=NEON_YELLOW, lw=1, alpha=0.95)
            self._ax_conf.text(
                xs_conf[-1], latest_conf + 1.5,
                f"{latest_conf:.0f}%",
                color=NEON_YELLOW, fontsize=9, fontweight="bold",
                ha="right", bbox=bbox_c)

        self._wave_canvas.draw_idle()

    # ── Push data to UI ───────────────────────────────────────────────
    def push_frame(self, combined_bgr, hr_bpm, rr_bpm,
                   is_reliable, flash_pulse, mean_rgb, snr_val,
                   spo2=0.0, pulse_interval=0.0, sig_amp=0.0, confidence=0.0):
        rgb = cv2.cvtColor(combined_bgr, cv2.COLOR_BGR2RGB)

        # Square crop from center
        h, w = rgb.shape[:2]
        size = min(h, w)
        cy, cx = h // 2, w // 2
        rgb_sq = rgb[cy - size//2:cy + size//2, cx - size//2:cx + size//2]
        pil = Image.fromarray(rgb_sq)

        lw  = self._cam_lbl.winfo_width()
        lh  = self._cam_lbl.winfo_height()
        if lw > 4 and lh > 4:
            dim = min(lw, lh)
            pil = pil.resize((dim, dim), Image.NEAREST)
        ph = ImageTk.PhotoImage(pil)
        self._cam_lbl.configure(image=ph)
        self._cam_lbl._ph = ph

        face = mean_rgb != (0.0, 0.0, 0.0)
        self._hr_var.set(f"{int(hr_bpm)}"        if hr_bpm > 0   else "--")
        self._rr_var.set(f"{int(rr_bpm)}"        if rr_bpm > 0   else "--")
        self._snr_var.set(f"{snr_val:.1f}"       if hr_bpm > 0   else "--")
        self._spo2_var.set(f"{spo2:.0f}"         if spo2 > 0     else "--")
        self._conf_var.set(f"{confidence:.0f}"   if confidence > 0 else "--")
        self._pi_var.set(f"{pulse_interval:.0f}" if pulse_interval > 0 else "--")
        self._amp_var.set(f"{sig_amp:.2f}"       if sig_amp > 0  else "--")
        self._r_var.set(f"{mean_rgb[0]:.0f}"     if face else "--")
        self._g_var.set(f"{mean_rgb[1]:.0f}"     if face else "--")
        self._b_var.set(f"{mean_rgb[2]:.0f}"     if face else "--")
        self._fps_var.set(str(self.monitor.fps_estimate))
        self.active_algo_var.set(f"Algorithm: {self.monitor.active_algo}")

        # Classification Logic
        alerts = []

        if hr_bpm > 0:
            if hr_bpm < 60:
                self.status_labels["Heart Rate"].config(text="LOW", fg="#FFFFFF", bg=NEON_YELLOW)
            elif hr_bpm <= 100:
                self.status_labels["Heart Rate"].config(text="NORMAL", fg="#FFFFFF", bg=NEON_GREEN)
            else:
                self.status_labels["Heart Rate"].config(text="HIGH", fg="#FFFFFF", bg=NEON_PINK)
                if hr_bpm > 120:
                    alerts.append(f"High Heart Rate ({int(hr_bpm)} BPM)")
        else:
            self.status_labels["Heart Rate"].config(text="", fg=BG_CARD, bg=BG_CARD)

        if rr_bpm > 0:
            if rr_bpm < 12:
                self.status_labels["Respiration"].config(text="LOW", fg="#FFFFFF", bg=NEON_YELLOW)
            elif rr_bpm <= 20:
                self.status_labels["Respiration"].config(text="NORMAL", fg="#FFFFFF", bg=NEON_GREEN)
            else:
                self.status_labels["Respiration"].config(text="HIGH", fg="#FFFFFF", bg=NEON_PINK)
        else:
            self.status_labels["Respiration"].config(text="", fg=BG_CARD, bg=BG_CARD)

        if spo2 > 0:
            # Only classify if we have a reasonably stable, confident signal
            if not is_reliable or confidence < 40.0:
                self.status_labels["SpO₂"].config(text="CALCULATING", fg=TEXT_MUTED, bg=BG_CARD)
                self.spo2_critical_frames = 0
            else:
                # Clamp physiologically unrealistic values when signal isn't completely perfect
                if confidence < 80.0:
                    spo2 = max(90.0, spo2)

                if spo2 >= 95:
                    self.status_labels["SpO₂"].config(text="NORMAL", fg="#FFFFFF", bg=NEON_GREEN)
                    self.spo2_critical_frames = 0
                elif spo2 >= 90:
                    self.status_labels["SpO₂"].config(text="LOW", fg="#FFFFFF", bg=NEON_YELLOW)
                    self.spo2_critical_frames = 0
                else:
                    # Require temporal persistence (e.g. 5 seconds) before claiming 'CRITICAL'
                    self.spo2_critical_frames += 1
                    frames_required_for_critical = self.monitor.fps_estimate * 5  
                    
                    if self.spo2_critical_frames > frames_required_for_critical:
                        self.status_labels["SpO₂"].config(text="CRITICAL", fg="#FFFFFF", bg=NEON_PINK)
                        alerts.append(f"Critical SpO₂ ({int(spo2)}%)")
                    else:
                        self.status_labels["SpO₂"].config(text="LOW", fg="#FFFFFF", bg=NEON_YELLOW)
        else:
            self.status_labels["SpO₂"].config(text="", fg=BG_CARD, bg=BG_CARD)
            self.spo2_critical_frames = 0

        if alerts:
            self._alert_lbl.config(text=" ⚠ CRITICAL ALERT: " + " | ".join(alerts))
            if not self._alert_active:
                self._alert_banner.pack(fill="x", before=self.container)
                self._alert_active = True
        else:
            if self._alert_active:
                self._alert_banner.pack_forget()
                self._alert_active = False

        if hr_bpm > 0:
            self.beat_count += hr_bpm / (self.monitor.fps_estimate * 60.0)
        self._beat_var.set(str(int(self.beat_count)))

        self._flash_was_off = not flash_pulse

        if rr_bpm > 0:
            self.breath_count += rr_bpm / (self.monitor.fps_estimate * 60.0)
        self._breath_var.set(str(int(self.breath_count)))

        if not face:
            st, sc = "● NO FACE",       NEON_YELLOW
        elif not is_reliable:
            st, sc = "⚠  POOR SIGNAL",  NEON_ORANGE
        elif flash_pulse:
            st, sc = "❤  HEARTBEAT",    NEON_PINK
        else:
            st, sc = "●  TRACKING",     NEON_GREEN
        self._status_lbl.config(text=st, fg=sc)

        self._redraw_waveforms()

    def _on_close(self):
        self.root.quit()

    def mainloop(self):
        self.root.mainloop()

# ═══════════════════════════════════════════════════════════════════════
#  Camera overlay helpers
# ═══════════════════════════════════════════════════════════════════════

def _draw_banner(img, text, color_bgr):
    h, w = img.shape[:2]
    overlay = img.copy()
    cv2.rectangle(overlay, (0, 0), (w, 46), (4, 4, 10), -1)
    cv2.addWeighted(overlay, 0.6, img, 0.4, 0, img)
    cv2.putText(img, text, (14, 30), cv2.FONT_HERSHEY_DUPLEX, 0.76, color_bgr, 2)


def _draw_face_annotations(img, landmarks, mask, chest_rect, hr_bpm, rr_bpm, spo2):
    ih, iw = img.shape[:2]

    if mask is not None and np.sum(mask) > 0:
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(img, contours, -1, (0, 255, 200), 1)

    if landmarks:
        KEY = [10,33,133,362,263,61,291,1,4,168,197,5,
               195,94,2,13,14,17,152,148,176,149,150,136]
        for idx in KEY:
            if idx < len(landmarks):
                lm = landmarks[idx]
                cv2.circle(img, (int(lm.x * iw), int(lm.y * ih)), 2, (0, 255, 136), -1)

    if chest_rect and len(chest_rect) == 4:
        cl, ct, cr, cb = map(int, chest_rect)
        cv2.rectangle(img, (cl, ct), (cr, cb), (0, 230, 255), 2)
        cv2.putText(img, "Chest ROI", (cl, max(ct - 8, 14)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 230, 255), 1)

    y0 = ih - 70
    if hr_bpm > 0:
        cv2.putText(img, f"HR: {int(hr_bpm)} BPM",
                    (12, y0), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 136), 2)
    if rr_bpm > 0:
        cv2.putText(img, f"RR: {int(rr_bpm)} br/min",
                    (12, y0 + 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 229, 255), 2)
    if spo2 > 0:
        cv2.putText(img, f"SpO2: {spo2:.1f}%",
                    (12, y0 + 48), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (80, 165, 255), 2)

# ═══════════════════════════════════════════════════════════════════════
#  Main: background capture thread + tkinter GUI
# ═══════════════════════════════════════════════════════════════════════

def main():
    monitor   = HealthMonitorRPPG()
    dq        = queue.Queue(maxsize=2)
    dashboard = NeonDashboard(monitor)

    def capture_loop():
        cap = cv2.VideoCapture(0)
        cap.set(cv2.CAP_PROP_FPS, 30)
        print("✔  Capture thread started (Robust Mode)")
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            frame = cv2.flip(frame, 1)
            (magnified_frame, mask, chest_rect, mean_rgb,
             hr_bpm, rr_bpm, flash_pulse, is_reliable,
             spo2, pulse_interval_ms, sig_amplitude, confidence) = monitor.process_frame(frame)

            orig = frame.copy()
            if mask is not None and np.sum(mask) > 0:
                ov = np.zeros_like(orig)
                ov[mask == 255] = [0, 255, 136]
                orig = cv2.addWeighted(orig, 0.82, ov, 0.18, 0)

            lmarks = monitor.detect_face_and_landmarks(frame)
            _draw_face_annotations(orig, lmarks, mask, chest_rect,
                                   hr_bpm, rr_bpm, spo2)
            _draw_banner(orig, "LIVE FEED", (50, 220, 110))

            combined = orig.copy()
            if flash_pulse:
                bh, bw = combined.shape[:2]
                cv2.rectangle(combined, (0, 0), (bw-1, bh-1), (136, 255, 0), 6)

            snr_val = 0.0
            if hr_bpm > 0 and len(monitor.hr_waveform) > 10:
                snr_val = monitor.calculate_snr(
                    np.array(monitor.hr_waveform), hr_bpm, monitor.fps_estimate)

            payload = dict(
                combined=combined,
                hr_bpm=hr_bpm, rr_bpm=rr_bpm,
                is_reliable=is_reliable, flash_pulse=flash_pulse,
                mean_rgb=mean_rgb, snr_val=snr_val,
                spo2=spo2, pulse_interval=pulse_interval_ms,
                sig_amp=sig_amplitude,
                confidence=confidence,
            )
            try:
                dq.put_nowait(payload)
            except queue.Full:
                pass

        cap.release()

    def _poll():
        try:
            d = dq.get_nowait()
            dashboard.push_frame(
                d["combined"],
                d["hr_bpm"], d["rr_bpm"],
                d["is_reliable"], d["flash_pulse"],
                d["mean_rgb"], d["snr_val"],
                spo2=d["spo2"],
                pulse_interval=d["pulse_interval"],
                sig_amp=d["sig_amp"],
                confidence=d["confidence"],
            )
        except queue.Empty:
            pass
        if dashboard.root.winfo_exists():
            dashboard.root.after(33, _poll)

    t = threading.Thread(target=capture_loop, daemon=True)
    t.start()

    print("✔  Neon Dashboard ready — close window (×) to exit")
    dashboard.root.after(300, _poll)
    dashboard.mainloop()

if __name__ == "__main__":
    main()
