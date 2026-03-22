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
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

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




# ═══════════════════════════════════════════════════════════════════════
#  NEON DASHBOARD  — tkinter + matplotlib
#  Black background · Neon colours · Scrollable waveforms · Counters
# ═══════════════════════════════════════════════════════════════════════

# Colour palette
NEON_GREEN  = "#00FF88"
NEON_CYAN   = "#00E5FF"
NEON_PINK   = "#FF2D78"
NEON_YELLOW = "#FFE600"
NEON_ORANGE = "#FF6B00"
NEON_PURPLE = "#BF5FFF"
BLACK       = "#000000"
DARK_CARD   = "#060612"
BORDER_COL  = "#1A1A2E"
GRID_COL    = "#0E0E1E"


class NeonDashboard:
    """Full-screen tkinter dashboard with scrollable waveforms and neon styling."""

    def __init__(self, monitor: "HealthMonitorRPPG"):
        self.monitor = monitor
        self._scroll_pos = 100          # 0=history start, 100=latest
        self.beat_count   = 0
        self.breath_count = 0
        self._prev_peak_count_hr = 0
        self._prev_peak_count_rr = 0
        self._flash_was_off = True

        self.root = tk.Tk()
        self.root.title("rPPG Vital Monitor  ◈  Neon Edition")
        self.root.configure(bg=BLACK)
        self.root.state("zoomed")
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

        self._build_ui()

    # ──────────────────────────────────────────────────────────────────
    # Build UI
    # ──────────────────────────────────────────────────────────────────
    def _build_ui(self):
        # ═══════════════════════════════════════════════════════════
        # IMPORTANT LAYOUT ORDER:
        #  1. Title bar  (top,    fixed height)
        #  2. Waveform   (bottom, fixed height ~280 px)  ← packed BEFORE mid
        #  3. Mid row    (fills remaining space)
        # Packing bottom-anchored widgets BEFORE expand=True widgets
        # guarantees they always get their space.
        # ═══════════════════════════════════════════════════════════

        # ── 1. Title bar ─────────────────────────────────────────────
        title_bar = tk.Frame(self.root, bg="#03030A", pady=5)
        title_bar.pack(fill="x", side="top")

        tk.Label(
            title_bar,
            text="  ◈  CONTACTLESS VITAL SIGNS MONITOR  ◈",
            fg=NEON_GREEN, bg="#03030A",
            font=("Courier New", 13, "bold"),
        ).pack(side="left", padx=16)

        self._status_lbl = tk.Label(
            title_bar, text="● INITIALIZING",
            fg=NEON_YELLOW, bg="#03030A",
            font=("Courier New", 10, "bold"),
        )
        self._status_lbl.pack(side="right", padx=20)

        # thin neon divider
        tk.Frame(self.root, bg=NEON_GREEN, height=2).pack(fill="x")

        # ── 2. Waveform section (packed BOTTOM before mid!) ───────────
        wave_container = tk.Frame(self.root, bg="#03030A",
                                   height=280)           # fixed height
        wave_container.pack(fill="x", side="bottom", padx=8, pady=(0, 6))
        wave_container.pack_propagate(False)             # lock the height
        self._build_wave_section(wave_container)

        # ── 3. Middle: cameras (left) + sidebar (right) ───────────────
        mid = tk.Frame(self.root, bg=BLACK)
        mid.pack(fill="both", expand=True, padx=8, pady=(4, 0))

        # Sidebar fixed 288 px — pack it FIRST so it's anchored right
        sidebar = tk.Frame(mid, bg=BLACK, width=288)
        sidebar.pack(side="right", fill="y", padx=(6, 0))
        sidebar.pack_propagate(False)
        self._build_sidebar(sidebar)

        # Camera pane fills remaining width
        cam_pane = tk.Frame(mid, bg=BLACK)
        cam_pane.pack(side="left", fill="both", expand=True)

        lrow = tk.Frame(cam_pane, bg=BLACK)
        lrow.pack(fill="x")
        tk.Label(lrow, text="▶  LIVE FEED",
                 fg=NEON_GREEN, bg=BLACK,
                 font=("Courier New", 9, "bold")).pack(side="left",  padx=10)
        tk.Label(lrow, text="▶  EVM MAGNIFIED  ×10",
                 fg=NEON_CYAN,  bg=BLACK,
                 font=("Courier New", 9, "bold")).pack(side="right", padx=10)

        self._cam_lbl = tk.Label(
            cam_pane, bg="#050510",
            highlightthickness=2, highlightbackground=NEON_GREEN,
        )
        # fill BOTH but DON'T expand past its parent
        self._cam_lbl.pack(fill="both", expand=True, pady=2)

    # ──────────────────────────────────────────────────────────────────
    # Sidebar: vital metric cards + counters
    # ──────────────────────────────────────────────────────────────────
    def _build_sidebar(self, parent):
        tk.Label(parent, text="◆  VITAL METRICS",
                 fg=NEON_GREEN, bg=BLACK,
                 font=("Courier New", 10, "bold")).pack(pady=(2, 6))

        # String vars
        self._hr_var     = tk.StringVar(value="--")
        self._rr_var     = tk.StringVar(value="--")
        self._snr_var    = tk.StringVar(value="--")
        self._beat_var   = tk.StringVar(value="0")
        self._breath_var = tk.StringVar(value="0")
        self._r_var      = tk.StringVar(value="--")
        self._g_var      = tk.StringVar(value="--")
        self._b_var      = tk.StringVar(value="--")
        self._fps_var    = tk.StringVar(value="30")

        # Metric cards
        cards = [
            ("❤  HEART RATE",       self._hr_var,     "BPM",           NEON_PINK  ),
            ("〜  RESPIRATION",      self._rr_var,     "breaths / min", NEON_CYAN  ),
            ("◉  SNR",               self._snr_var,    "dB  signal quality", NEON_GREEN),
            ("♡  BEATS (total)",     self._beat_var,   "detected beats",NEON_PINK  ),
            ("∞  BREATHS (total)",   self._breath_var, "detected breaths",NEON_CYAN ),
        ]
        for (title, var, unit, col) in cards:
            self._neon_card(parent, title, var, unit, col)

        # RGB row
        rl = tk.Label(parent, text="◆  SKIN CHANNELS",
                      fg=NEON_PURPLE, bg=BLACK,
                      font=("Courier New", 9, "bold"))
        rl.pack(pady=(6, 2))

        rgb_row = tk.Frame(parent, bg=BLACK)
        rgb_row.pack(fill="x")
        for ch, var, col in [("R", self._r_var, "#FF4455"),
                              ("G", self._g_var, "#44FF88"),
                              ("B", self._b_var, "#4499FF")]:
            f = tk.Frame(rgb_row, bg=DARK_CARD,
                         highlightthickness=1, highlightbackground=col,
                         padx=6, pady=5)
            f.pack(side="left", expand=True, fill="x", padx=2)
            tk.Label(f, text=ch,     fg=col, bg=DARK_CARD,
                     font=("Courier New", 8, "bold")).pack()
            tk.Label(f, textvariable=var, fg=col, bg=DARK_CARD,
                     font=("Courier New", 13, "bold")).pack()

        # FPS
        fps_f = tk.Frame(parent, bg=DARK_CARD,
                         highlightthickness=1, highlightbackground=BORDER_COL,
                         pady=5, padx=10)
        fps_f.pack(fill="x", pady=(6, 0))
        tk.Label(fps_f, text="FPS  ", fg="#555577", bg=DARK_CARD,
                 font=("Courier New", 8)).pack(side="left")
        tk.Label(fps_f, textvariable=self._fps_var,
                 fg=NEON_YELLOW, bg=DARK_CARD,
                 font=("Courier New", 16, "bold")).pack(side="left")

    def _neon_card(self, parent, title, var, unit, color):
        card = tk.Frame(parent, bg=DARK_CARD, padx=12, pady=7,
                        highlightthickness=1, highlightbackground=color)
        card.pack(fill="x", pady=3)
        # top accent bar
        tk.Frame(card, bg=color, height=2).pack(fill="x", pady=(0, 4))
        tk.Label(card, text=title, fg=color, bg=DARK_CARD,
                 font=("Courier New", 8, "bold")).pack(anchor="w")
        tk.Label(card, textvariable=var, fg=color, bg=DARK_CARD,
                 font=("Courier New", 22, "bold")).pack(anchor="w")
        tk.Label(card, text=unit, fg="#444466", bg=DARK_CARD,
                 font=("Courier New", 7)).pack(anchor="w")

    # ──────────────────────────────────────────────────────────────────
    # Waveform section
    # ──────────────────────────────────────────────────────────────────
    def _build_wave_section(self, outer):
        outer.configure(bg="#03030A")

        header = tk.Frame(outer, bg="#03030A")
        header.pack(fill="x", padx=8)
        tk.Label(header, text="━━  WAVEFORM HISTORY  ━━",
                 fg=NEON_PURPLE, bg="#03030A",
                 font=("Courier New", 9, "bold")).pack(side="left")
        tk.Label(header, text="(scroll slider to navigate history)",
                 fg="#333355", bg="#03030A",
                 font=("Courier New", 8)).pack(side="left", padx=12)

        # Scroll slider
        scroll_frame = tk.Frame(outer, bg="#03030A")
        scroll_frame.pack(fill="x", padx=8, pady=(2, 0))

        self._scroll_var = tk.IntVar(value=100)
        tk.Scale(
            scroll_frame,
            from_=0, to=100,
            orient="horizontal",
            variable=self._scroll_var,
            bg="#03030A", fg=NEON_PURPLE,
            troughcolor="#0E0E1E",
            highlightthickness=0,
            showvalue=False,
            command=lambda v: None,
        ).pack(fill="x")

        # Window-size selector
        wsel = tk.Frame(outer, bg="#03030A")
        wsel.pack(anchor="e", padx=8)
        tk.Label(wsel, text="Window:", fg="#444466", bg="#03030A",
                 font=("Courier New", 8)).pack(side="left")
        self._window_var = tk.IntVar(value=150)
        for w, lbl in [(75, "2.5s"), (150, "5s"), (300, "10s")]:
            tk.Radiobutton(
                wsel, text=lbl, variable=self._window_var, value=w,
                fg=NEON_PURPLE, bg="#03030A",
                selectcolor="#0E0E1E",
                font=("Courier New", 8),
                activebackground="#03030A",
            ).pack(side="left", padx=4)

        # Matplotlib figure
        self._fig = Figure(figsize=(16, 2.8), dpi=80, facecolor="#03030A")
        self._ax_hr = self._fig.add_subplot(2, 1, 1, facecolor=BLACK)
        self._ax_rr = self._fig.add_subplot(2, 1, 2, facecolor=BLACK)
        self._fig.subplots_adjust(left=0.04, right=0.99,
                                   top=0.90, bottom=0.10, hspace=0.55)

        for ax, title, col in [
            (self._ax_hr, "PULSE  /  HR", NEON_PINK),
            (self._ax_rr, "RESPIRATION", NEON_CYAN),
        ]:
            ax.set_title(title, color=col, fontsize=8,
                         fontfamily="monospace", pad=3)
            ax.tick_params(colors="#222244", labelsize=6)
            ax.spines[:].set_color(BORDER_COL)
            ax.grid(True, color=GRID_COL, linewidth=0.6)

        self._wave_canvas = FigureCanvasTkAgg(self._fig, master=outer)
        self._wave_canvas.get_tk_widget().pack(fill="x", padx=8, pady=(2, 0))

    # ──────────────────────────────────────────────────────────────────
    # Waveform redraw
    # ──────────────────────────────────────────────────────────────────
    def _redraw_waveforms(self):
        scroll  = self._scroll_var.get()        # 0..100
        window  = self._window_var.get()        # data points

        for ax, sig_src, line_col, fill_col, peak_col, badge_txt in [
            (self._ax_hr,
             list(self.monitor.hr_waveform),
             NEON_PINK,   "#3D001A", NEON_YELLOW,
             f"{int(self.monitor.hr_waveform[-1]*100) if self.monitor.hr_waveform else 0}"),
            (self._ax_rr,
             list(self.monitor.rr_waveform),
             NEON_CYAN,   "#00202B", NEON_GREEN,
             ""),
        ]:
            ax.cla()
            ax.set_facecolor(BLACK)
            ax.tick_params(colors="#222244", labelsize=6)
            ax.spines[:].set_color(BORDER_COL)
            ax.grid(True, color=GRID_COL, linewidth=0.6)

            sig = sig_src
            if len(sig) < 2:
                ax.text(0.5, 0.5, "Collecting data…",
                        ha="center", va="center",
                        color="#222244", fontsize=9,
                        transform=ax.transAxes)
                continue

            total   = len(sig)
            end_abs = int(total * scroll / 100) if scroll < 100 else total
            end_abs = max(window, end_abs)
            end_abs = min(end_abs, total)
            start_abs = max(0, end_abs - window)

            display = np.array(sig[start_abs:end_abs], dtype=np.float32)
            xs = np.arange(start_abs, start_abs + len(display))

            # Normalize
            mn, mx = display.min(), display.max()
            if mx - mn > 1e-6:
                display = (display - mn) / (mx - mn)
            else:
                display = np.zeros_like(display)

            # Filled glow + line
            ax.fill_between(xs, display, alpha=0.30, color=fill_col)
            ax.plot(xs, display, color=line_col, linewidth=1.5, zorder=3)

            # Peak markers
            if len(display) > 5:
                peaks, _ = find_peaks(display, distance=5, height=0.3)
                if len(peaks):
                    ax.scatter(xs[peaks], display[peaks],
                               color=peak_col, s=25, zorder=5,
                               marker="^", linewidths=0)

            ax.set_ylim(-0.05, 1.15)
            ax.set_xlim(start_abs, start_abs + window)

            # Live value badge (rightmost text)
            if scroll == 100 and len(sig):
                ax.text(0.98, 0.88, f"latest: {sig[-1]:.3f}",
                        transform=ax.transAxes,
                        ha="right", va="top",
                        color="#555577", fontsize=7,
                        fontfamily="monospace")

        self._wave_canvas.draw_idle()

    # ──────────────────────────────────────────────────────────────────
    # Called every frame from background thread via root.after
    # ──────────────────────────────────────────────────────────────────
    def push_frame(self, combined_bgr, hr_bpm, rr_bpm,
                   is_reliable, flash_pulse, mean_rgb, snr_val):
        """Update all widgets with new data. Must be called on main thread."""
        # ── Camera image ──────────────────────────────────────────────
        rgb = cv2.cvtColor(combined_bgr, cv2.COLOR_BGR2RGB)
        pil = Image.fromarray(rgb)
        # Fit to label size
        lw = self._cam_lbl.winfo_width()
        lh = self._cam_lbl.winfo_height()
        if lw > 4 and lh > 4:
            pil = pil.resize((lw, lh), Image.NEAREST)
        ph = ImageTk.PhotoImage(pil)
        self._cam_lbl.configure(image=ph)
        self._cam_lbl._ph = ph          # prevent GC

        # ── Vital values ─────────────────────────────────────────────
        face = mean_rgb != (0.0, 0.0, 0.0)
        self._hr_var.set(f"{int(hr_bpm)}" if hr_bpm > 0 else "--")
        self._rr_var.set(f"{int(rr_bpm)}" if rr_bpm > 0 else "--")
        self._snr_var.set(f"{snr_val:.1f}" if hr_bpm > 0 else "--")

        # Beat counter: increment on each rising edge of flash_pulse
        if flash_pulse and self._flash_was_off:
            self.beat_count += 1
        self._flash_was_off = not flash_pulse
        self._beat_var.set(str(self.beat_count))

        # Breath counter: estimate from rr_bpm
        if rr_bpm > 0:
            breaths_elapsed = rr_bpm / (self.monitor.fps_estimate * 60)
            self.breath_count = int(self.breath_count + breaths_elapsed)
        self._breath_var.set(str(self.breath_count))

        self._r_var.set(f"{mean_rgb[0]:.0f}" if face else "--")
        self._g_var.set(f"{mean_rgb[1]:.0f}" if face else "--")
        self._b_var.set(f"{mean_rgb[2]:.0f}" if face else "--")
        self._fps_var.set(str(self.monitor.fps_estimate))

        # ── Status label ─────────────────────────────────────────────
        if not face:
            st, sc = "● NO FACE",        NEON_YELLOW
        elif not is_reliable:
            st, sc = "⚠  POOR SIGNAL",   NEON_ORANGE
        elif flash_pulse:
            st, sc = "❤  HEARTBEAT",     NEON_PINK
        else:
            st, sc = "●  TRACKING OK",   NEON_GREEN
        self._status_lbl.config(text=st, fg=sc)

        # ── Waveforms ────────────────────────────────────────────────
        self._redraw_waveforms()

    def _on_close(self):
        self.root.quit()

    def mainloop(self):
        self.root.mainloop()


# ═══════════════════════════════════════════════════════════════════════
#  Camera overlay helpers (drawn on OpenCV frames before display)
# ═══════════════════════════════════════════════════════════════════════

def _draw_banner(img, text, color_bgr):
    """Dark semi-transparent top banner with label text."""
    h, w = img.shape[:2]
    overlay = img.copy()
    cv2.rectangle(overlay, (0, 0), (w, 46), (4, 4, 10), -1)
    cv2.addWeighted(overlay, 0.6, img, 0.4, 0, img)
    cv2.putText(img, text, (14, 30),
                cv2.FONT_HERSHEY_DUPLEX, 0.76, color_bgr, 2)


def _draw_face_annotations(img, landmarks, mask, chest_rect, hr_bpm, rr_bpm):
    """Overlay face-mesh dots, ROI contour, chest box, vital counters."""
    ih, iw = img.shape[:2]

    # ROI mask outline (cyan)
    if mask is not None and np.sum(mask) > 0:
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL,
                                        cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(img, contours, -1, (0, 255, 200), 1)

    # Key landmark dots (neon green scattered points on face)
    if landmarks:
        KEY = [10, 33, 133, 362, 263, 61, 291, 1, 4, 168, 197, 5,
               195, 94, 2, 13, 14, 17, 152, 148, 176, 149, 150, 136,
               172, 58, 132, 93, 234, 127]
        for idx in KEY:
            if idx < len(landmarks):
                lm = landmarks[idx]
                x, y = int(lm.x * iw), int(lm.y * ih)
                cv2.circle(img, (x, y), 2, (0, 255, 136), -1)

    # Chest ROI box (neon yellow)
    if chest_rect and len(chest_rect) == 4:
        cl, ct, cr, cb = chest_rect
        cv2.rectangle(img, (cl, ct), (cr, cb), (0, 230, 255), 2)
        cv2.putText(img, "Chest ROI", (cl, max(ct - 8, 14)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 230, 255), 1)

    # Bottom-left vital overlays on frame
    y0 = ih - 50
    if hr_bpm > 0:
        cv2.putText(img, f"HR: {int(hr_bpm)} BPM", (12, y0),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 136), 2)
    if rr_bpm > 0:
        cv2.putText(img, f"RR: {int(rr_bpm)} br/min", (12, y0 + 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 229, 255), 2)


# ═══════════════════════════════════════════════════════════════════════
#  Main: capture thread + tkinter main‑loop
# ═══════════════════════════════════════════════════════════════════════

def main():
    monitor = HealthMonitorRPPG()

    # Shared data between producer (camera) and consumer (GUI)
    _data_queue: "queue.Queue[dict]" = queue.Queue(maxsize=2)

    dashboard = NeonDashboard(monitor)

    # ── Camera capture thread ─────────────────────────────────────────
    def capture_loop():
        cap = cv2.VideoCapture(0)
        cap.set(cv2.CAP_PROP_FPS, 30)
        print("Starting capture thread…")
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            frame = cv2.flip(frame, 1)
            (magnified_frame, mask, chest_rect,
             mean_rgb, hr_bpm, rr_bpm,
             flash_pulse, is_reliable) = monitor.process_frame(frame)

            # ── Build combined camera frame ──────────────────────────
            orig = frame.copy()

            # Face ROI overlay
            if mask is not None and np.sum(mask) > 0:
                ov = np.zeros_like(orig)
                ov[mask == 255] = [0, 255, 136]
                orig = cv2.addWeighted(orig, 0.82, ov, 0.18, 0)

            # Capture landmarks for annotation
            lmarks = monitor.detect_face_and_landmarks(frame)

            _draw_face_annotations(orig, lmarks, mask, chest_rect, hr_bpm, rr_bpm)
            _draw_banner(orig, "LIVE FEED", (50, 220, 110))

            mag = magnified_frame.copy()
            _draw_banner(mag, "EVM MAGNIFIED x10", (255, 165, 80))

            combined = cv2.hconcat([orig, mag])

            # Pulse flash border
            if flash_pulse:
                bh, bw = combined.shape[:2]
                cv2.rectangle(combined, (0, 0), (bw - 1, bh - 1),
                               (80, 45, 220), 6)

            # SNR
            snr_val = 0.0
            if hr_bpm > 0 and len(monitor.hr_waveform) > 10:
                snr_val = monitor.calculate_snr(
                    np.array(monitor.hr_waveform),
                    hr_bpm, monitor.fps_estimate)

            payload = dict(
                combined=combined,
                hr_bpm=hr_bpm, rr_bpm=rr_bpm,
                is_reliable=is_reliable,
                flash_pulse=flash_pulse,
                mean_rgb=mean_rgb,
                snr_val=snr_val,
            )
            # Non-blocking put — skip if GUI hasn't consumed yet
            try:
                _data_queue.put_nowait(payload)
            except queue.Full:
                pass

        cap.release()
        print("Capture thread ended.")

    # ── Poll queue from main thread via root.after ─────────────────
    def _poll():
        try:
            d = _data_queue.get_nowait()
            dashboard.push_frame(
                d["combined"],
                d["hr_bpm"], d["rr_bpm"],
                d["is_reliable"], d["flash_pulse"],
                d["mean_rgb"], d["snr_val"],
            )
        except queue.Empty:
            pass
        if dashboard.root.winfo_exists():
            dashboard.root.after(33, _poll)     # ~30 fps GUI refresh

    # Start camera in background thread
    t = threading.Thread(target=capture_loop, daemon=True)
    t.start()

    print("Starting Neon Dashboard… Press the window's X to exit.")
    dashboard.root.after(200, _poll)    # first poll after 200 ms warmup
    dashboard.mainloop()


if __name__ == "__main__":
    main()
