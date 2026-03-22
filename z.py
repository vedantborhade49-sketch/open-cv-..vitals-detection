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
        filtered_stack = sel.ideal_bandpass_filter(tensor_stack)
        amplified      = filtered_stack[-1] * self.alpha
        overlay        = self.collapse_pyramid(amplified, target_shape)
        magnified      = np.clip(frame.copy().astype(np.float32) + overlay, 0, 255)
        return magnified.astype(np.uint8)


# ═══════════════════════════════════════════════════════════════════════
#  rPPG Health Monitor (all signal processing)
# ═══════════════════════════════════════════════════════════════════════

class HealthMonitorRPPG:
    def __init__(self):
        self.hr_waveform   = []
        self.rr_waveform   = []
        self.spo2_waveform = []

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
        self.evm = RealTimeEVM(buffer_size=150, levels=3, alpha=10,
                               low_hz=0.8, high_hz=3.0, fps=self.fps_estimate)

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

    def bandpass_filter(self, signal, low, high, fs, order=3):
        nyq  = 0.5 * fs
        lo   = low / nyq
        hi   = high / nyq
        if len(signal) <= order * 3 or lo >= 1.0 or hi >= 1.0:
            return signal
        b, a = butter(order, [lo, hi], btype='band')
        return filtfilt(b, a, signal)

    # ── MediaPipe face & ROI ──────────────────────────────────────────

    def detect_face_and_landmarks(self, frame):
        rgb   = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_im = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result = self.detector.detect(mp_im)
        if result.face_landmarks:
            return result.face_landmarks[0]
        return None

    def extract_roi(self, frame, landmarks):
        ih, iw, _ = frame.shape
        points = np.array([(int(lm.x * iw), int(lm.y * ih)) for lm in landmarks])
        mask   = np.zeros((ih, iw), dtype=np.uint8)
        for idx_set in [self.FOREHEAD_INDICES, self.LEFT_CHEEK_INDICES, self.RIGHT_CHEEK_INDICES]:
            pts  = points[idx_set]
            hull = cv2.convexHull(pts)
            cv2.fillPoly(mask, [hull], 255)
        return mask

    def extract_chest_roi(self, frame, landmarks):
        ih, iw, _ = frame.shape
        points  = np.array([(int(lm.x * iw), int(lm.y * ih)) for lm in landmarks])
        chin_y  = np.max(points[:, 1])
        fw      = np.max(points[:, 0]) - np.min(points[:, 0])
        cx      = int(np.mean(points[:, 0]))
        ct = min(chin_y + int(ih * 0.05), ih - 1)
        cb = min(ct + int(ih * 0.25), ih - 1)
        cl = max(cx - int(fw * 0.8), 0)
        cr = min(cx + int(fw * 0.8), iw - 1)
        if cb <= ct or cr <= cl:
            return None, (0, 0, 0, 0)
        roi  = frame[ct:cb, cl:cr]
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        return np.mean(gray), (cl, ct, cr, cb)

    def extract_signal(self, frame, mask):
        if np.sum(mask) > 0:
            mean_bgr = cv2.mean(frame, mask=mask)[:3]
            return mean_bgr[::-1]   # BGR→RGB
        return (0.0, 0.0, 0.0)

    # ── Main processing pipeline ──────────────────────────────────────

    def process_frame(self, frame):
        landmarks       = self.detect_face_and_landmarks(frame)
        magnified_frame = self.evm.process(frame)

        if not landmarks:
            empty = np.zeros(frame.shape[:2], dtype=np.uint8)
            return (magnified_frame, empty, None,
                    (0.0, 0.0, 0.0), 0, 0, False, False, 0.0, 0.0, 0.0)

        mask = self.extract_roi(magnified_frame, landmarks)
        mean_rgb = self.extract_signal(magnified_frame, mask)
        self.rgb_signals.append(mean_rgb)
        if len(self.rgb_signals) > 300:
            self.rgb_signals.pop(0)

        chest_mean, chest_rect = self.extract_chest_roi(frame, landmarks)
        if chest_mean is not None:
            self.chest_signals.append(chest_mean)
            if len(self.chest_signals) > 300:
                self.chest_signals.pop(0)

        hr_bpm = rr_bpm = 0
        snr = spo2 = pulse_interval_ms = sig_amplitude = 0.0
        flash_pulse = False
        is_reliable = True

        # ── Heart Rate ────────────────────────────────────────────────
        if len(self.rgb_signals) >= self.fps_estimate * 5:
            g_signal = np.array([s[1] for s in self.rgb_signals])
            g_data   = self.detrend_signal(g_signal)
            filt_hr  = self.bandpass_filter(g_data, 0.8, 3.0, self.fps_estimate)

            self.hr_waveform.append(float(filt_hr[-1]))
            if len(self.hr_waveform) > 300:
                self.hr_waveform.pop(0)

            hr_peaks, _ = find_peaks(filt_hr, distance=self.fps_estimate / 2)
            hr_dur = len(g_signal) / self.fps_estimate
            calc_hr = (len(hr_peaks) / hr_dur) * 60 if hr_dur > 0 else 0

            if 40 < calc_hr < 180:
                hr_bpm = calc_hr
                snr    = self.calculate_snr(filt_hr, hr_bpm, self.fps_estimate)
                if snr < 1.0:
                    is_reliable = False

            if len(hr_peaks) > 0 and is_reliable:
                if len(g_signal) - hr_peaks[-1] < 3:
                    if self.pulse_flash_timer <= 0:
                        self.pulse_flash_timer = 10

        if self.pulse_flash_timer > 0 and is_reliable:
            flash_pulse = True
            self.pulse_flash_timer -= 1

        # ── Respiration ───────────────────────────────────────────────
        if len(self.chest_signals) >= self.fps_estimate * 3:
            c_signal = np.array(self.chest_signals)
            c_data   = self.detrend_signal(c_signal)
            filt_rr  = self.bandpass_filter(c_data, 0.1, 0.5, self.fps_estimate)

            self.rr_waveform.append(float(filt_rr[-1]))
            if len(self.rr_waveform) > 300:
                self.rr_waveform.pop(0)

            rr_peaks, _ = find_peaks(filt_rr, distance=self.fps_estimate * 2)
            rr_dur  = len(c_signal) / self.fps_estimate
            calc_rr = (len(rr_peaks) / rr_dur) * 60 if rr_dur > 0 else 0

            if 6 < calc_rr < 30:
                rr_bpm = calc_rr

        # ── SpO2 (RGB ratio method) ───────────────────────────────────
        if len(self.rgb_signals) >= self.fps_estimate * 5:
            r_sig = np.array([s[0] for s in self.rgb_signals], dtype=np.float32)
            b_sig = np.array([s[2] for s in self.rgb_signals], dtype=np.float32)
            g_sig = np.array([s[1] for s in self.rgb_signals], dtype=np.float32)

            r_ac = self.bandpass_filter(r_sig - np.mean(r_sig), 0.8, 3.0, self.fps_estimate)
            b_ac = self.bandpass_filter(b_sig - np.mean(b_sig), 0.8, 3.0, self.fps_estimate)
            g_ac = self.bandpass_filter(g_sig - np.mean(g_sig), 0.8, 3.0, self.fps_estimate)

            r_rms = float(np.sqrt(np.mean(r_ac ** 2))) if np.std(r_ac) > 0 else 1e-6
            b_rms = float(np.sqrt(np.mean(b_ac ** 2))) if np.std(b_ac) > 0 else 1e-6
            r_dc  = float(np.mean(r_sig))
            b_dc  = float(np.mean(b_sig))

            if b_dc > 0 and b_rms > 0:
                ratio   = (r_rms / max(r_dc, 1)) / (b_rms / max(b_dc, 1))
                spo2    = float(np.clip(110.0 - 25.0 * ratio, 85.0, 100.0))

            # SpO2 waveform (running value)
            self.spo2_waveform.append(spo2)
            if len(self.spo2_waveform) > 300:
                self.spo2_waveform.pop(0)

            # Pulse interval & signal amplitude
            if hr_bpm > 0:
                pulse_interval_ms = 60000.0 / hr_bpm
            sig_amplitude = float(np.max(g_ac) - np.min(g_ac)) if len(g_ac) > 0 else 0.0

        return (magnified_frame, mask, chest_rect, mean_rgb,
                hr_bpm, rr_bpm, flash_pulse, is_reliable,
                spo2, pulse_interval_ms, sig_amplitude)


# ═══════════════════════════════════════════════════════════════════════
#  NEON DASHBOARD  — tkinter + matplotlib
#  Black background · Neon colours · Scrollable waveforms · Counters
# ═══════════════════════════════════════════════════════════════════════

NEON_GREEN  = "#00FF88"
NEON_CYAN   = "#00E5FF"
NEON_PINK   = "#FF2D78"
NEON_YELLOW = "#FFE600"
NEON_ORANGE = "#FF6B00"
NEON_PURPLE = "#BF5FFF"
NEON_SPO2   = "#FF9900"
BLACK       = "#000000"
DARK_CARD   = "#060612"
BORDER_COL  = "#1A1A2E"
GRID_COL    = "#0E0E1E"


class NeonDashboard:
    """Full-screen tkinter dashboard with scrollable waveforms and neon styling."""

    def __init__(self, monitor):
        self.monitor        = monitor
        self.beat_count     = 0
        self.breath_count   = 0
        self._flash_was_off = True

        self.root = tk.Tk()
        self.root.title("rPPG Vital Monitor  ◈  Neon Edition")
        self.root.configure(bg=BLACK)
        self.root.state("zoomed")
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)
        self._build_ui()

    # ──────────────────────────────────────────────────────────────────
    # Layout (bottom-first trick so waveforms never get pushed off-screen)
    # ──────────────────────────────────────────────────────────────────
    def _build_ui(self):
        # 1 ── Title bar
        title_bar = tk.Frame(self.root, bg="#03030A", pady=5)
        title_bar.pack(fill="x", side="top")
        tk.Label(title_bar,
                 text="  ◈  CONTACTLESS VITAL SIGNS MONITOR  ◈",
                 fg=NEON_GREEN, bg="#03030A",
                 font=("Courier New", 13, "bold")).pack(side="left", padx=16)
        self._status_lbl = tk.Label(title_bar, text="● INITIALIZING",
                                     fg=NEON_YELLOW, bg="#03030A",
                                     font=("Courier New", 10, "bold"))
        self._status_lbl.pack(side="right", padx=20)
        tk.Frame(self.root, bg=NEON_GREEN, height=2).pack(fill="x")

        # 2 ── Waveform section (packed BOTTOM first so it ALWAYS gets space)
        wave_outer = tk.Frame(self.root, bg="#03030A", height=310)
        wave_outer.pack(fill="x", side="bottom", padx=8, pady=(0, 6))
        wave_outer.pack_propagate(False)
        self._build_wave_section(wave_outer)

        # 3 ── Middle: cameras (left) + scrollable sidebar (right)
        mid = tk.Frame(self.root, bg=BLACK)
        mid.pack(fill="both", expand=True, padx=8, pady=(4, 0))

        # Sidebar — fixed 296px, packed BEFORE camera so it anchors right
        sidebar = tk.Frame(mid, bg=BLACK, width=296)
        sidebar.pack(side="right", fill="y", padx=(6, 0))
        sidebar.pack_propagate(False)
        self._build_sidebar(sidebar)

        # Camera pane — fills remaining width, height capped
        cam_pane = tk.Frame(mid, bg=BLACK)
        cam_pane.pack(side="left", fill="both", expand=True)
        cam_pane.configure(height=360)
        cam_pane.pack_propagate(False)

        lrow = tk.Frame(cam_pane, bg=BLACK)
        lrow.pack(fill="x")
        tk.Label(lrow, text="▶  LIVE FEED", fg=NEON_GREEN, bg=BLACK,
                 font=("Courier New", 9, "bold")).pack(side="left",  padx=10)
        tk.Label(lrow, text="▶  EVM MAGNIFIED  ×10", fg=NEON_CYAN, bg=BLACK,
                 font=("Courier New", 9, "bold")).pack(side="right", padx=10)
        self._cam_lbl = tk.Label(cam_pane, bg="#050510",
                                  highlightthickness=2,
                                  highlightbackground=NEON_GREEN)
        self._cam_lbl.pack(fill="both", expand=True, pady=2)

    # ──────────────────────────────────────────────────────────────────
    # Scrollable sidebar
    # ──────────────────────────────────────────────────────────────────
    def _build_sidebar(self, parent):
        # String vars
        self._hr_var     = tk.StringVar(value="--")
        self._rr_var     = tk.StringVar(value="--")
        self._snr_var    = tk.StringVar(value="--")
        self._spo2_var   = tk.StringVar(value="--")
        self._pi_var     = tk.StringVar(value="--")
        self._amp_var    = tk.StringVar(value="--")
        self._beat_var   = tk.StringVar(value="0")
        self._breath_var = tk.StringVar(value="0")
        self._r_var      = tk.StringVar(value="--")
        self._g_var      = tk.StringVar(value="--")
        self._b_var      = tk.StringVar(value="--")
        self._fps_var    = tk.StringVar(value="30")

        tk.Label(parent, text="◆  VITAL METRICS",
                 fg=NEON_GREEN, bg=BLACK,
                 font=("Courier New", 9, "bold")).pack(pady=(2, 1))
        tk.Label(parent, text="scroll ↕ inside panel",
                 fg="#333355", bg=BLACK,
                 font=("Courier New", 7)).pack()

        # Canvas + scrollbar
        sc_frame = tk.Frame(parent, bg=BLACK)
        sc_frame.pack(fill="both", expand=True)

        canvas = tk.Canvas(sc_frame, bg=BLACK, highlightthickness=0)
        vsb    = tk.Scrollbar(sc_frame, orient="vertical", command=canvas.yview,
                               bg="#050510", troughcolor="#0E0E1E")
        canvas.configure(yscrollcommand=vsb.set)
        vsb.pack(side="right", fill="y")
        canvas.pack(side="left", fill="both", expand=True)

        inner = tk.Frame(canvas, bg=BLACK)
        win   = canvas.create_window((0, 0), window=inner, anchor="nw")

        def _on_inner_config(e):
            canvas.configure(scrollregion=canvas.bbox("all"))
        def _on_canvas_config(e):
            canvas.itemconfig(win, width=canvas.winfo_width())

        inner.bind("<Configure>", _on_inner_config)
        canvas.bind("<Configure>", _on_canvas_config)
        canvas.bind_all("<MouseWheel>",
                        lambda e: canvas.yview_scroll(int(-1*(e.delta/120)), "units"))

        # Cards
        cards = [
            ("❤  HEART RATE",      self._hr_var,     "BPM",               NEON_PINK  ),
            ("〜  RESPIRATION",     self._rr_var,     "breaths / min",     NEON_CYAN  ),
            ("💉  SpO2  (est.)",   self._spo2_var,   "% oxygen saturation",NEON_SPO2  ),
            ("◉  SIGNAL  SNR",     self._snr_var,    "dB quality",        NEON_GREEN ),
            ("⏱  PULSE INTERVAL", self._pi_var,     "ms between beats",  NEON_YELLOW),
            ("〰  SIG AMPLITUDE",  self._amp_var,    "AC peak-to-peak",   NEON_PURPLE),
            ("♡  BEATS  (total)", self._beat_var,   "detected beats",    NEON_PINK  ),
            ("∞  BREATHS (total)", self._breath_var, "detected breaths",  NEON_CYAN  ),
        ]
        for (title, var, unit, col) in cards:
            self._neon_card(inner, title, var, unit, col)

        # Skin channel mini-cards
        tk.Label(inner, text="◆  SKIN  RGB  CHANNELS",
                 fg=NEON_PURPLE, bg=BLACK,
                 font=("Courier New", 8, "bold")).pack(pady=(6, 2))
        rgb_row = tk.Frame(inner, bg=BLACK)
        rgb_row.pack(fill="x")
        for ch, var, col in [("R", self._r_var, "#FF4455"),
                              ("G", self._g_var, "#44FF88"),
                              ("B", self._b_var, "#4499FF")]:
            f = tk.Frame(rgb_row, bg=DARK_CARD,
                         highlightthickness=1, highlightbackground=col,
                         padx=4, pady=4)
            f.pack(side="left", expand=True, fill="x", padx=1)
            tk.Label(f, text=ch, fg=col, bg=DARK_CARD,
                     font=("Courier New", 7, "bold")).pack()
            tk.Label(f, textvariable=var, fg=col, bg=DARK_CARD,
                     font=("Courier New", 11, "bold")).pack()

        fps_f = tk.Frame(inner, bg=DARK_CARD,
                         highlightthickness=1, highlightbackground=BORDER_COL,
                         pady=4, padx=8)
        fps_f.pack(fill="x", pady=(6, 0))
        tk.Label(fps_f, text="FPS ", fg="#555577", bg=DARK_CARD,
                 font=("Courier New", 7)).pack(side="left")
        tk.Label(fps_f, textvariable=self._fps_var, fg=NEON_YELLOW, bg=DARK_CARD,
                 font=("Courier New", 14, "bold")).pack(side="left")

    def _neon_card(self, parent, title, var, unit, color):
        card = tk.Frame(parent, bg=DARK_CARD, padx=10, pady=5,
                        highlightthickness=1, highlightbackground=color)
        card.pack(fill="x", pady=2)
        tk.Frame(card, bg=color, height=2).pack(fill="x", pady=(0, 3))
        tk.Label(card, text=title, fg=color, bg=DARK_CARD,
                 font=("Courier New", 8, "bold")).pack(anchor="w")
        tk.Label(card, textvariable=var, fg=color, bg=DARK_CARD,
                 font=("Courier New", 17, "bold")).pack(anchor="w")
        tk.Label(card, text=unit, fg="#444466", bg=DARK_CARD,
                 font=("Courier New", 7)).pack(anchor="w")

    # ──────────────────────────────────────────────────────────────────
    # 3-panel waveform section (HR · Respiration · SpO2)
    # ──────────────────────────────────────────────────────────────────
    def _build_wave_section(self, outer):
        header = tk.Frame(outer, bg="#03030A")
        header.pack(fill="x", padx=8, pady=(3, 0))
        tk.Label(header, text="━━  LIVE WAVEFORMS  ━━",
                 fg=NEON_PURPLE, bg="#03030A",
                 font=("Courier New", 9, "bold")).pack(side="left")
        tk.Label(header, text="← drag slider to scroll history →",
                 fg="#333355", bg="#03030A",
                 font=("Courier New", 7)).pack(side="left", padx=10)

        # Scroll slider
        ctrl = tk.Frame(outer, bg="#03030A")
        ctrl.pack(fill="x", padx=8)
        self._scroll_var = tk.IntVar(value=100)
        tk.Scale(ctrl, from_=0, to=100, orient="horizontal",
                 variable=self._scroll_var,
                 bg="#03030A", fg=NEON_PURPLE, troughcolor=GRID_COL,
                 highlightthickness=0, showvalue=False,
                 length=600).pack(side="left", fill="x", expand=True)

        # Window size toggle
        self._window_var = tk.IntVar(value=150)
        for w, lbl in [(75, "2.5s"), (150, "5s"), (300, "10s")]:
            tk.Radiobutton(ctrl, text=lbl, variable=self._window_var, value=w,
                           fg=NEON_PURPLE, bg="#03030A",
                           selectcolor=GRID_COL, activebackground="#03030A",
                           font=("Courier New", 8)).pack(side="left", padx=3)

        # Matplotlib figure — 3 rows
        self._fig = Figure(figsize=(16, 2.6), dpi=85, facecolor="#03030A")
        self._ax_hr  = self._fig.add_subplot(3, 1, 1, facecolor=BLACK)
        self._ax_rr  = self._fig.add_subplot(3, 1, 2, facecolor=BLACK)
        self._ax_sp  = self._fig.add_subplot(3, 1, 3, facecolor=BLACK)
        self._fig.subplots_adjust(left=0.03, right=0.99,
                                   top=0.93, bottom=0.06, hspace=0.90)

        for ax, title, col in [
            (self._ax_hr, "PULSE / HR",       NEON_PINK),
            (self._ax_rr, "RESPIRATION",      NEON_CYAN),
            (self._ax_sp, "SpO2  (est.)",     NEON_SPO2),
        ]:
            ax.set_title(title, color=col, fontsize=8,
                         fontfamily="monospace", pad=2)
            ax.tick_params(colors="#222244", labelsize=6)
            ax.spines[:].set_color(BORDER_COL)
            ax.grid(True, color=GRID_COL, linewidth=0.6)

        self._wave_canvas = FigureCanvasTkAgg(self._fig, master=outer)
        self._wave_canvas.get_tk_widget().pack(fill="both", expand=True, padx=8)

    def _redraw_waveforms(self):
        scroll = self._scroll_var.get()
        window = self._window_var.get()

        for ax, sig_list, line_col, fill_col, pk_col in [
            (self._ax_hr, list(self.monitor.hr_waveform),
             NEON_PINK,   "#3D001A", NEON_YELLOW),
            (self._ax_rr, list(self.monitor.rr_waveform),
             NEON_CYAN,   "#00202B", NEON_GREEN),
            (self._ax_sp, list(self.monitor.spo2_waveform),
             NEON_SPO2,   "#2A1500", NEON_YELLOW),
        ]:
            ax.cla()
            ax.set_facecolor(BLACK)
            ax.tick_params(colors="#222244", labelsize=6)
            ax.spines[:].set_color(BORDER_COL)
            ax.grid(True, color=GRID_COL, linewidth=0.6)

            if len(sig_list) < 2:
                ax.text(0.5, 0.5, "Collecting data…",
                        ha="center", va="center", color="#333355",
                        fontsize=8, transform=ax.transAxes)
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

            ax.fill_between(xs, display, alpha=0.28, color=fill_col)
            ax.plot(xs, display, color=line_col, linewidth=1.5, zorder=3)

            if len(display) > 5:
                peaks, _ = find_peaks(display, distance=5, height=0.3)
                if len(peaks):
                    ax.scatter(xs[peaks], display[peaks],
                               color=pk_col, s=22, marker="^",
                               zorder=5, linewidths=0)

            ax.set_ylim(-0.05, 1.15)
            ax.set_xlim(start_idx, start_idx + window)

        self._wave_canvas.draw_idle()

    # ──────────────────────────────────────────────────────────────────
    # Update called every frame from main thread
    # ──────────────────────────────────────────────────────────────────
    def push_frame(self, combined_bgr, hr_bpm, rr_bpm,
                   is_reliable, flash_pulse, mean_rgb, snr_val,
                   spo2=0.0, pulse_interval=0.0, sig_amp=0.0):
        # Camera image
        rgb = cv2.cvtColor(combined_bgr, cv2.COLOR_BGR2RGB)
        pil = Image.fromarray(rgb)
        lw  = self._cam_lbl.winfo_width()
        lh  = self._cam_lbl.winfo_height()
        if lw > 4 and lh > 4:
            pil = pil.resize((lw, lh), Image.NEAREST)
        ph = ImageTk.PhotoImage(pil)
        self._cam_lbl.configure(image=ph)
        self._cam_lbl._ph = ph

        # Vitals
        face = mean_rgb != (0.0, 0.0, 0.0)
        self._hr_var.set(f"{int(hr_bpm)}"        if hr_bpm > 0   else "--")
        self._rr_var.set(f"{int(rr_bpm)}"        if rr_bpm > 0   else "--")
        self._snr_var.set(f"{snr_val:.1f}"       if hr_bpm > 0   else "--")
        self._spo2_var.set(f"{spo2:.1f} %"       if spo2 > 0     else "--")
        self._pi_var.set(f"{pulse_interval:.0f}" if pulse_interval > 0 else "--")
        self._amp_var.set(f"{sig_amp:.2f}"       if sig_amp > 0  else "--")
        self._r_var.set(f"{mean_rgb[0]:.0f}"     if face else "--")
        self._g_var.set(f"{mean_rgb[1]:.0f}"     if face else "--")
        self._b_var.set(f"{mean_rgb[2]:.0f}"     if face else "--")
        self._fps_var.set(str(self.monitor.fps_estimate))

        # Beat / breath counters
        if flash_pulse and self._flash_was_off:
            self.beat_count += 1
        self._flash_was_off = not flash_pulse
        self._beat_var.set(str(self.beat_count))

        if rr_bpm > 0:
            self.breath_count += rr_bpm / (self.monitor.fps_estimate * 60)
        self._breath_var.set(str(int(self.breath_count)))

        # Status badge
        if not face:
            st, sc = "● NO FACE",       NEON_YELLOW
        elif not is_reliable:
            st, sc = "⚠  POOR SIGNAL",  NEON_ORANGE
        elif flash_pulse:
            st, sc = "❤  HEARTBEAT",    NEON_PINK
        else:
            st, sc = "●  TRACKING OK",  NEON_GREEN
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
        cl, ct, cr, cb = chest_rect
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
        print("✔  Capture thread started")
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            frame = cv2.flip(frame, 1)
            (magnified_frame, mask, chest_rect, mean_rgb,
             hr_bpm, rr_bpm, flash_pulse, is_reliable,
             spo2, pulse_interval_ms, sig_amplitude) = monitor.process_frame(frame)

            # Build combined view
            orig = frame.copy()
            if mask is not None and np.sum(mask) > 0:
                ov = np.zeros_like(orig)
                ov[mask == 255] = [0, 255, 136]
                orig = cv2.addWeighted(orig, 0.82, ov, 0.18, 0)

            lmarks = monitor.detect_face_and_landmarks(frame)
            _draw_face_annotations(orig, lmarks, mask, chest_rect,
                                   hr_bpm, rr_bpm, spo2)
            _draw_banner(orig, "LIVE FEED", (50, 220, 110))

            mag = magnified_frame.copy()
            _draw_banner(mag, "EVM MAGNIFIED x10", (255, 165, 80))

            combined = cv2.hconcat([orig, mag])

            if flash_pulse:
                bh, bw = combined.shape[:2]
                cv2.rectangle(combined, (0, 0), (bw-1, bh-1), (80, 45, 220), 6)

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
