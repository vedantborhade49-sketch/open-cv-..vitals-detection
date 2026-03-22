import cv2
import numpy as np
import mediapipe as mp
import scipy.fftpack as fftpack
from scipy.signal import find_peaks, butter, filtfilt
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

class RealTimeEVM:
    """
    Real-Time Eulerian Video Magnification (EVM)
    Amplifies subtle colour variations (like blood pulse) using Spatial Pyramids and Temporal Bandpass Filtering.
    """
    def __init__(self, buffer_size=150, levels=3, alpha=20, low_hz=0.8, high_hz=3.0, fps=30):
        self.buffer_size = buffer_size
        self.levels = levels
        self.alpha = alpha
        self.low_hz = low_hz
        self.high_hz = high_hz
        self.fps = fps
        
        # Buffer to store the lowest resolution spatial pyramid level for each frame
        self.tensor_buffer = []

    def build_gaussian_pyramid(self, frame):
        """Builds a Gaussian spatial pyramid and returns the lowest resolution level."""
        current = frame.astype(np.float32)
        for _ in range(self.levels):
            current = cv2.pyrDown(current)
        return current

    def collapse_pyramid(self, low_res_frame, target_shape):
        """Upsamples the amplified low-resolution frame back to the original size."""
        current = low_res_frame
        for _ in range(self.levels):
            current = cv2.pyrUp(current)
            
        # Ensure dimensions match target shape exactly (pyrUp can cause off-by-1 sizing issues)
        current = cv2.resize(current, (target_shape[1], target_shape[0]))
        return current

    def ideal_bandpass_filter(self, tensor_stack):
        """Applies an ideal bandpass filter on the temporal axis using FFT."""
        # tensor_stack shape: (time, height, width, channels)
        fft_stack = fftpack.fft(tensor_stack, axis=0)
        frequencies = fftpack.fftfreq(tensor_stack.shape[0], d=1.0/self.fps)
        
        # Create a mask for the desired frequency range (Heart Rate / Respiration)
        bound_low = (np.abs(frequencies - self.low_hz)).argmin()
        bound_high = (np.abs(frequencies - self.high_hz)).argmin()
        
        # Zero out frequencies outside the desired band
        fft_stack[:bound_low] = 0
        fft_stack[bound_high:-bound_high] = 0
        fft_stack[-bound_low:] = 0
        
        # Inverse FFT to get the filtered signal back in the time domain
        filtered_stack = fftpack.ifft(fft_stack, axis=0)
        return np.abs(filtered_stack)

    def process(self, frame):
        """Processes a single frame through the EVM pipeline."""
        target_shape = frame.shape
        
        # 1. Spatial Downsampling (Get lowest level of Gaussian Pyramid)
        low_res = self.build_gaussian_pyramid(frame)
        self.tensor_buffer.append(low_res)
        
        # Maintain buffer size
        if len(self.tensor_buffer) > self.buffer_size:
            self.tensor_buffer.pop(0)
            
        # If we don't have enough frames yet, just return the original frame
        if len(self.tensor_buffer) < 30:
            return frame
            
        # 2. Temporal Filtering
        # Stack into a 4D array: (time, height, width, 3)
        tensor_stack = np.array(self.tensor_buffer)
        
        # Apply Temporal Bandpass Filter
        filtered_stack = self.ideal_bandpass_filter(tensor_stack)
        
        # Get the most recent filtered low-res frame
        latest_filtered_low_res = filtered_stack[-1]
        
        # 3. Spatial Upsampling (Amplify & Reconstruct)
        # Multiply by amplification factor alpha
        amplified_low_res = latest_filtered_low_res * self.alpha
        
        # Collapse pyramid (upsample back to original resolution)
        amplified_overlay = self.collapse_pyramid(amplified_low_res, target_shape)
        
        # 4. Synthesize final magnified frame
        # Blend the amplified overlay onto the original frame carefully to prevent pixel overflow (negative colours)
        magnified_frame = frame.copy().astype(np.float32)
        # Add the amplified color differences directly
        magnified_frame += amplified_overlay
        # Clip to valid 8-bit image range
        magnified_frame = np.clip(magnified_frame, 0, 255).astype(np.uint8)
        
        return magnified_frame

class HealthMonitorRPPG:
    def __init__(self):
        self.hr_waveform = []
        self.rr_waveform = []
        # Initialize MediaPipe Face Mesh using the new Tasks API
        base_options = python.BaseOptions(model_asset_path='face_landmarker.task')
        options = vision.FaceLandmarkerOptions(
            base_options=base_options,
            output_face_blendshapes=False,
            output_facial_transformation_matrixes=False,
            num_faces=1
        )
        self.detector = vision.FaceLandmarker.create_from_options(options)
        
        # Region of Interest (ROI) definitions using MediaPipe landmark indices
        # Approximate indices for Forehead, Left Cheek, and Right Cheek
        self.FOREHEAD_INDICES = [10, 109, 67, 103, 54, 104, 68, 71, 139, 108, 151, 337, 299, 333, 297, 338]
        self.LEFT_CHEEK_INDICES = [118, 119, 100, 126, 209, 49, 50, 205, 207, 214, 212, 210, 211, 32, 208, 199]
        self.RIGHT_CHEEK_INDICES = [347, 348, 329, 355, 429, 279, 280, 425, 427, 434, 432, 430, 431, 262, 428, 419]
        
        self.rgb_signals = []
        self.chest_signals = []
        
        # Track estimated vitals
        self.fps_estimate = 30 # Default starting estimate
        self.pulse_flash_timer = 0
        
        # Initialize EVM Module for Heart Rate frequencies (0.8 Hz to 3.0 Hz)
        # Reduced alpha (e.g. 10) for a much subtler, natural magnification effect
        self.evm = RealTimeEVM(buffer_size=150, levels=3, alpha=10, low_hz=0.8, high_hz=3.0, fps=self.fps_estimate)

    def calculate_snr(self, signal, hr_bpm, fps):
        """Calculates Signal-To-Noise Ratio (SNR) of the estimated heart rate."""
        if len(signal) == 0 or hr_bpm == 0:
            return 0.0
            
        # Frequency domain transformation (Welch's method or basic FFT)
        n = len(signal)
        freqs = fftpack.fftfreq(n, d=1.0/fps)
        fft_mags = np.abs(fftpack.fft(signal))
        
        # Only look at positive frequencies
        pos_mask = freqs > 0
        freqs = freqs[pos_mask]
        fft_mags = fft_mags[pos_mask]
        
        # Identify the target heart rate frequency
        target_f = hr_bpm / 60.0
        
        # Define a narrow band around the target frequency (e.g. +/- 0.2 Hz)
        signal_band = (freqs >= (target_f - 0.2)) & (freqs <= (target_f + 0.2))
        noise_band = ~signal_band & (freqs >= 0.8) & (freqs <= 3.0) # Rest of the HR band
        
        signal_power = np.sum(fft_mags[signal_band] ** 2) if np.any(signal_band) else 0.0
        noise_power = np.sum(fft_mags[noise_band] ** 2) if np.any(noise_band) else 0.0001 # prevent div by zero
        
        snr = 10 * np.log10(signal_power / noise_power)
        return snr

    def detrend_signal(self, signal, lambda_val=100):
        """Removes global motion artifacts and detrends using a rolling average."""
        window_size = int(self.fps_estimate) # 1 second window
        if len(signal) < window_size:
            return signal - np.mean(signal)
            
        # Moving average subtraction detrending
        trend = np.convolve(signal, np.ones(window_size)/window_size, mode='same')
        detrended = signal - trend
        
        # Z-Score Normalization to flatten magnitude physical swings
        std = np.std(detrended)
        if std > 0:
            detrended = detrended / std
            
        return detrended

    def bandpass_filter(self, signal, low, high, fs, order=3):
        """Applies a bandpass filter to a signal."""
        nyq = 0.5 * fs
        low = low / nyq
        high = high / nyq
        
        # Check if the signal is too short or if the filter is invalid
        if len(signal) <= order * 3 or low >= 1.0 or high >= 1.0:
            return signal
            
        b, a = butter(order, [low, high], btype='band')
        return filtfilt(b, a, signal)

    def detect_face_and_landmarks(self, frame):
        """Detects face and tracks facial landmarks using MediaPipe."""
        # Convert the frame to MediaPipe Image format
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        
        # Detect landmarks
        detection_result = self.detector.detect(mp_image)
        
        if detection_result.face_landmarks:
            # We enforce num_faces=1, so we take the first parsed face
            return detection_result.face_landmarks[0]
        return None

    def extract_roi(self, frame, landmarks):
        """Defines polygon regions for forehead/cheeks and creates masks."""
        ih, iw, _ = frame.shape
        
        # Convert landmark normalized coordinates to pixel coordinates
        points = np.array([(int(landmark.x * iw), int(landmark.y * ih)) for landmark in landmarks])
        
        mask = np.zeros((ih, iw), dtype=np.uint8)
        
        # Get region points
        forehead_pts = points[self.FOREHEAD_INDICES]
        left_cheek_pts = points[self.LEFT_CHEEK_INDICES]
        right_cheek_pts = points[self.RIGHT_CHEEK_INDICES]
        
        # Create convex hulls for the regions to form polygons
        forehead_poly = cv2.convexHull(forehead_pts)
        left_cheek_poly = cv2.convexHull(left_cheek_pts)
        right_cheek_poly = cv2.convexHull(right_cheek_pts)
        
        # Fill polygons on the mask with white (255)
        cv2.fillPoly(mask, [forehead_poly], 255)
        cv2.fillPoly(mask, [left_cheek_poly], 255)
        cv2.fillPoly(mask, [right_cheek_poly], 255)
        
        return mask

    def extract_chest_roi(self, frame, landmarks):
        """Extracts vertical motion pixels from a generated chest bounding box below the face."""
        ih, iw, _ = frame.shape
        points = np.array([(int(landmark.x * iw), int(landmark.y * ih)) for landmark in landmarks])
        
        # Determine Face Bounding Box Bottom
        chin_y = np.max(points[:, 1])
        face_width = np.max(points[:, 0]) - np.min(points[:, 0])
        center_x = int(np.mean(points[:, 0]))
        
        # Project Chest Bounding Box
        chest_top = min(chin_y + int(ih * 0.05), ih - 1)
        chest_bottom = min(chest_top + int(ih * 0.25), ih - 1)
        chest_left = max(center_x - int(face_width * 0.8), 0)
        chest_right = min(center_x + int(face_width * 0.8), iw - 1)
        
        if chest_bottom <= chest_top or chest_right <= chest_left:
            return None, (0, 0, 0, 0)
            
        chest_roi = frame[chest_top:chest_bottom, chest_left:chest_right]
        gray_chest = cv2.cvtColor(chest_roi, cv2.COLOR_BGR2GRAY)
        
        # Return average intensity (motion shift substitute) and rect coords for debugging
        return np.mean(gray_chest), (chest_left, chest_top, chest_right, chest_bottom)

    def extract_signal(self, frame, mask):
        """Extracts the mean RGB values from the masked skin region."""
        # Calculate mean using the mask
        if np.sum(mask) > 0:
            # cv2.mean returns (B, G, R, A)
            mean_val = cv2.mean(frame, mask=mask)[:3]
            # Convert BGR to RGB
            mean_rgb = mean_val[::-1]
            return mean_rgb
        return (0.0, 0.0, 0.0)

    def visualize(self, frame, mask):
        """Creates a visualization showing the selected ROI on the face."""
        # Create a colored overlay for the mask (Green color)
        overlay = np.zeros_like(frame)
        overlay[mask == 255] = [0, 255, 0]
        
        # Blend the frame and the overlay
        highlighted_face = cv2.addWeighted(frame, 0.7, overlay, 0.3, 0)
        return highlighted_face

    def process_frame(self, frame):
        """Complete processing pipeline for a single frame."""
        # Detect landmarks on the ORIGINAL raw frame (EVM distortion confuses MediaPipe)
        landmarks = self.detect_face_and_landmarks(frame)
        
        # Apply Eulerian Video Magnification (EVM) to the entire frame
        magnified_frame = self.evm.process(frame)
        
        if landmarks:
            # 1. Create mask for ROI matching the face landmarks
            mask = self.extract_roi(magnified_frame, landmarks)
            
            # 2. Extract mean RGB values from the explicitly MAGNIFIED skin regions
            mean_rgb = self.extract_signal(magnified_frame, mask)
            
            # 3. Append Facial Color to time-series
            self.rgb_signals.append(mean_rgb)
            if len(self.rgb_signals) > 300:
                self.rgb_signals.pop(0)

            # Extract Chest Region for Physical Respiration Tracking
            chest_mean, chest_rect = self.extract_chest_roi(frame, landmarks)
            if chest_mean is not None:
                self.chest_signals.append(chest_mean)
                if len(self.chest_signals) > 300:
                    self.chest_signals.pop(0)
                
            # 4. Calculate Vitals History
            hr_bpm = 0
            rr_bpm = 0
            snr = 0.0
            flash_pulse = False
            is_reliable = True
            
            if len(self.rgb_signals) >= self.fps_estimate * 5:
                # Extract the GREEN channel for Heart Rate (index 1 from RGB tuple)
                g_signal = np.array([sig[1] for sig in self.rgb_signals])
                
                # Apply Motion Artifact Removal (Detrending & Normalization)
                g_data = self.detrend_signal(g_signal)
                
                # Filter Heart Rate (0.8 Hz to 3 Hz -> 48 BPM to 180 BPM)
                filtered_hr = self.bandpass_filter(g_data, 0.8, 3.0, self.fps_estimate)
                # Store HR waveform for visualization
                self.hr_waveform.append(filtered_hr[-1])
                if len(self.hr_waveform) > 300:
                    self.hr_waveform.pop(0)
                # Find peaks for HR
                hr_peaks, _ = find_peaks(filtered_hr, distance=self.fps_estimate/2)
                
                hr_duration = len(g_signal) / self.fps_estimate
                calc_hr = (len(hr_peaks) / hr_duration) * 60
                
                if 40 < calc_hr < 180:
                    hr_bpm = calc_hr
                    snr = self.calculate_snr(filtered_hr, hr_bpm, self.fps_estimate)
                    
                    # Signal Quality Assessment Rule
                    if snr < 1.0:
                        is_reliable = False
                
                # Determine if a newly detected peak just occurred (e.g. within the last 3 frames to allow for computation delay)
                if len(hr_peaks) > 0 and is_reliable:
                    latest_peak_idx = hr_peaks[-1]
                    # If the peak is near the end of our current buffer and we aren't already flashing
                    if len(g_signal) - latest_peak_idx < 3:
                        if self.pulse_flash_timer <= 0:
                            self.pulse_flash_timer = 10 # Flash for 10 frames (~330ms)
                            
            # Process the flash duration timer
            if self.pulse_flash_timer > 0 and is_reliable:
                flash_pulse = True
                self.pulse_flash_timer -= 1
            
            if len(self.chest_signals) >= self.fps_estimate * 10:
                # Analyze physical chest motion variations
                c_signal = np.array(self.chest_signals)
                
                # Detrend global shake noise from the chest camera movements
                c_data = self.detrend_signal(c_signal)
                
                # Filter Respiration Rate (0.1 Hz to 0.5 Hz -> 6 to 30 breaths/min)
                filtered_rr = self.bandpass_filter(c_data, 0.1, 0.5, self.fps_estimate)
                # Store respiration waveform
                self.rr_waveform.append(filtered_rr[-1])
                if len(self.rr_waveform) > 300:
                    self.rr_waveform.pop(0)
                # Find peaks for RR
                rr_peaks, _ = find_peaks(filtered_rr, distance=self.fps_estimate*2)
                
                rr_duration = len(c_signal) / self.fps_estimate
                calc_rr = (len(rr_peaks) / rr_duration) * 60
                
                if 6 < calc_rr < 30:
                    rr_bpm = calc_rr

            # 5. Visualization (Dashboard Base)
            # We don't draw the overlay here anymore, we'll build the dashboard in the main loop
            # so we can return both the original and magnified frames cleanly.
            
            return magnified_frame, mask, chest_rect, mean_rgb, hr_bpm, rr_bpm, flash_pulse, is_reliable
            
        else:
            # Return original frame and empty mask if no face detected
            return magnified_frame, np.zeros(frame.shape[:2], dtype=np.uint8), None, (0.0, 0.0, 0.0), 0, 0, False, False



def main():
    monitor = HealthMonitorRPPG()
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FPS, 30)
    print("Starting Contactless Health Monitoring (rPPG)...")
    print("Press ESC to exit.")

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)
        magnified_frame, mask, chest_rect, mean_rgb, hr_bpm, rr_bpm, flash_pulse, is_reliable = monitor.process_frame(frame)

        # --- Prepare camera views ---
        original_display = frame.copy()

        overlay_orig = np.zeros_like(original_display)
        if mask is not None and np.sum(mask) > 0:
            overlay_orig[mask == 255] = [0, 255, 0]
            original_display = cv2.addWeighted(original_display, 0.8, overlay_orig, 0.2, 0)

        if chest_rect and len(chest_rect) == 4:
            c_left, c_top, c_right, c_bottom = chest_rect
            cv2.rectangle(original_display, (c_left, c_top), (c_right, c_bottom), (0, 220, 255), 2)
            cv2.putText(original_display, "Chest ROI",
                        (c_left, max(c_top - 8, 14)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 220, 255), 1)

        _add_label_banner(original_display, "LIVE FEED", (50, 220, 110))

        magnified_display = magnified_frame.copy()
        _add_label_banner(magnified_display, "EVM MAGNIFIED x10", (80, 165, 255))

        # --- Layout ---
        cam_h, cam_w = original_display.shape[:2]
        total_width = cam_w * 2

        # --- Vitals strip ---
        vitals_panel = _build_vitals_panel(
            total_width, 210,
            hr_bpm, rr_bpm, is_reliable, flash_pulse,
            mean_rgb, monitor
        )

        # --- Waveforms ---
        wave_h = 140
        pulse_wave = draw_waveform(
            monitor.hr_waveform, total_width, wave_h,
            (50, 230, 100), "PULSE WAVEFORM",
            f"{int(hr_bpm)} BPM" if hr_bpm > 0 else "Calculating..."
        )
        resp_wave = draw_waveform(
            monitor.rr_waveform, total_width, wave_h,
            (80, 160, 255), "RESPIRATION WAVEFORM",
            f"{int(rr_bpm)} br/min" if rr_bpm > 0 else "Analyzing..."
        )

        # --- Compose ---
        top_row = cv2.hconcat([original_display, magnified_display])
        dashboard = cv2.vconcat([top_row, vitals_panel, pulse_wave, resp_wave])

        cv2.imshow("rPPG Health Monitor", dashboard)
        if cv2.waitKey(1) & 0xFF == 27:
            break

    cap.release()
    cv2.destroyAllWindows()


# ---------------------------------------------------------------------------
# Semi-transparent label banner on a camera frame
# ---------------------------------------------------------------------------
def _add_label_banner(img, text, color):
    h, w = img.shape[:2]
    overlay = img.copy()
    cv2.rectangle(overlay, (0, 0), (w, 46), (8, 8, 14), -1)
    cv2.addWeighted(overlay, 0.65, img, 0.35, 0, img)
    cv2.putText(img, text, (14, 30), cv2.FONT_HERSHEY_DUPLEX, 0.78, color, 2)


# ---------------------------------------------------------------------------
# Full-width vitals strip with dark metric cards
# ---------------------------------------------------------------------------
def _build_vitals_panel(width, height, hr_bpm, rr_bpm, is_reliable,
                         flash_pulse, mean_rgb, monitor):
    BG      = (18, 18, 28)
    DIVIDER = (55, 55, 75)
    WHITE   = (235, 235, 235)
    GREY    = (140, 140, 160)
    GREEN   = (50, 230, 100)
    ORANGE  = (80, 165, 255)
    RED_BAD = (70, 70, 220)

    panel = np.full((height, width, 3), BG, dtype=np.uint8)

    # Top accent line
    cv2.line(panel, (0, 0), (width, 0), GREEN, 3)

    # Title
    cv2.putText(panel, "CONTACTLESS VITAL SIGNS MONITOR",
                (20, 34), cv2.FONT_HERSHEY_DUPLEX, 0.85, WHITE, 2)

    # Status badge
    face_detected = mean_rgb != (0.0, 0.0, 0.0)
    if not face_detected:
        badge_txt, badge_bg, badge_tc = "  NO FACE  ", (40, 40, 120), (120, 120, 255)
    elif not is_reliable:
        badge_txt, badge_bg, badge_tc = "  POOR SIGNAL  ", (35, 35, 110), RED_BAD
    else:
        badge_txt, badge_bg, badge_tc = "  SIGNAL OK  ", (18, 65, 28), GREEN

    (btw, _), _ = cv2.getTextSize(badge_txt, cv2.FONT_HERSHEY_SIMPLEX, 0.62, 1)
    bx = width - btw - 32
    cv2.rectangle(panel, (bx - 8, 10), (bx + btw + 8, 44), badge_bg, -1)
    cv2.putText(panel, badge_txt, (bx, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.62, badge_tc, 2)

    cv2.line(panel, (0, 50), (width, 50), DIVIDER, 1)

    # Metric cards
    card_top = 57
    card_bot = height - 10
    lbl_y    = card_top + 26
    unit_y   = card_top + 48
    val_y    = card_bot - 18

    snr_val = 0.0
    if hr_bpm > 0 and len(monitor.hr_waveform) > 10:
        snr_val = monitor.calculate_snr(
            np.array(monitor.hr_waveform), hr_bpm, monitor.fps_estimate)

    cards = [
        (20,   "HEART RATE",
         f"{int(hr_bpm)} BPM" if hr_bpm > 0 else "-- BPM",
         "Heart beats / min",
         GREEN if is_reliable else ORANGE),

        (230,  "RESPIRATION",
         f"{int(rr_bpm)} br/min" if rr_bpm > 0 else "-- br/min",
         "Breaths per minute",
         ORANGE),

        (450,  "SNR",
         f"{snr_val:.1f} dB" if hr_bpm > 0 else "-- dB",
         "Signal quality",
         GREEN if snr_val >= 1.0 else RED_BAD),

        (660,  "SKIN  R",
         f"{mean_rgb[0]:.0f}" if face_detected else "--",
         "Red channel",
         (80, 80, 235)),

        (840,  "SKIN  G",
         f"{mean_rgb[1]:.0f}" if face_detected else "--",
         "Green channel",
         (60, 200, 70)),

        (1020, "SKIN  B",
         f"{mean_rgb[2]:.0f}" if face_detected else "--",
         "Blue channel",
         (220, 135, 60)),

        (1200, "FPS",
         f"{monitor.fps_estimate}",
         "Sampling rate",
         GREY),
    ]

    card_w = 195
    for (cx, lbl, val, unit, col) in cards:
        if cx + card_w > width:
            break
        cv2.rectangle(panel, (cx, card_top), (cx + card_w, card_bot), (26, 26, 40), -1)
        cv2.rectangle(panel, (cx, card_top), (cx + card_w, card_bot), DIVIDER, 1)
        cv2.rectangle(panel, (cx, card_top), (cx + card_w, card_top + 4), col, -1)
        cv2.putText(panel, lbl,  (cx + 10, lbl_y),  cv2.FONT_HERSHEY_SIMPLEX, 0.52, GREY,   1)
        cv2.putText(panel, unit, (cx + 10, unit_y), cv2.FONT_HERSHEY_SIMPLEX, 0.38, DIVIDER, 1)
        cv2.putText(panel, val,  (cx + 10, val_y),  cv2.FONT_HERSHEY_DUPLEX,  0.9,  col,    2)

    if flash_pulse and hr_bpm > 0:
        cv2.putText(panel, "<3", (190, val_y),
                    cv2.FONT_HERSHEY_DUPLEX, 0.9, (60, 60, 230), 2)

    return panel


# ---------------------------------------------------------------------------
# Waveform panel with glow fill, grid, live value badge
# ---------------------------------------------------------------------------
def draw_waveform(signal, width, height, color, title="", live_val=""):
    BG = (12, 12, 20)
    canvas = np.full((height, width, 3), BG, dtype=np.uint8)

    for gy in range(height // 4, height, height // 4):
        cv2.line(canvas, (0, gy), (width, gy), (32, 32, 48), 1)

    if title:
        cv2.putText(canvas, title, (16, 26),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

    if live_val:
        (tw, _), _ = cv2.getTextSize(live_val, cv2.FONT_HERSHEY_SIMPLEX, 0.62, 1)
        cv2.rectangle(canvas, (width - tw - 24, 6), (width - 8, 34), (32, 32, 50), -1)
        cv2.putText(canvas, live_val, (width - tw - 16, 26),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.62, color, 2)

    if len(signal) < 2:
        cv2.putText(canvas, "Collecting data...",
                    (width // 2 - 90, height // 2 + 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (70, 70, 90), 1)
        return canvas

    sig = np.array(signal, dtype=np.float32)
    sig_norm = (sig - np.min(sig)) / (np.max(sig) - np.min(sig) + 1e-6)
    sig_px = (sig_norm * (height - 30)).astype(int) + 10

    step = width / len(sig_px)
    pts = [(int(i * step), height - sig_px[i]) for i in range(len(sig_px))]

    fill_pts = [(pts[0][0], height)] + pts + [(pts[-1][0], height)]
    glow = tuple(max(0, c - 155) for c in color)
    cv2.fillPoly(canvas, [np.array(fill_pts, dtype=np.int32)], glow)

    for i in range(1, len(pts)):
        cv2.line(canvas, pts[i-1], pts[i], color, 2)

    if pts:
        cv2.circle(canvas, pts[-1], 4, (255, 255, 255), -1)

    return canvas


if __name__ == "__main__":
    main()
