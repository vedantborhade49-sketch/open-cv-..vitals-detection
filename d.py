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
        # Initialize MediaPipe Face Mesh using the new Tasks API
        base_options = python.BaseOptions(model_asset_path='face_landmarker.task')
        options = vision.FaceLandmarkerOptions(base_options=base_options,
                                               output_face_blendshapes=False,
                                               output_facial_transformation_matrixes=False,
                                               num_faces=1)
        self.detector = vision.FaceLandmarker.create_from_options(options)
        
        # Region of Interest (ROI) definitions using MediaPipe landmark indices
        # Approximate indices for Forehead, Left Cheek, and Right Cheek
        self.FOREHEAD_INDICES = [10, 109, 67, 103, 54, 104, 68, 71, 139, 108, 151, 337, 299, 333, 297, 338]
        self.LEFT_CHEEK_INDICES = [118, 119, 100, 126, 209, 49, 50, 205, 207, 214, 212, 210, 211, 32, 208, 199]
        self.RIGHT_CHEEK_INDICES = [347, 348, 329, 355, 429, 279, 280, 425, 427, 434, 432, 430, 431, 262, 428, 419]
        
        self.rgb_signals = []
        
        # Track estimated vitals
        self.fps_estimate = 30 # Default starting estimate
        self.pulse_flash_timer = 0
        
        # Initialize EVM Module for Heart Rate frequencies (0.8 Hz to 3.0 Hz)
        # Reduced alpha (e.g. 10) for a much subtler, natural magnification effect
        self.evm = RealTimeEVM(buffer_size=150, levels=3, alpha=10, low_hz=0.8, high_hz=3.0, fps=self.fps_estimate)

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
            
            # 3. Append to time-series
            self.rgb_signals.append(mean_rgb)
            
            # Keep signal list manageable, e.g., last 300 frames (10s at 30 fps)
            if len(self.rgb_signals) > 300:
                self.rgb_signals.pop(0)
                
            # 4. Calculate Vitals History
            hr_bpm = 0
            rr_bpm = 0
            flash_pulse = False
            
            if len(self.rgb_signals) >= self.fps_estimate * 5:
                # Extract the GREEN channel for Heart Rate (index 1 from RGB tuple)
                g_signal = np.array([sig[1] for sig in self.rgb_signals])
                g_data = g_signal - np.mean(g_signal)
                
                # Filter Heart Rate (0.8 Hz to 3 Hz -> 48 BPM to 180 BPM)
                filtered_hr = self.bandpass_filter(g_data, 0.8, 3.0, self.fps_estimate)
                
                # Find peaks for HR
                hr_peaks, _ = find_peaks(filtered_hr, distance=self.fps_estimate/2)
                
                hr_duration = len(g_signal) / self.fps_estimate
                calc_hr = (len(hr_peaks) / hr_duration) * 60
                
                if 40 < calc_hr < 180:
                    hr_bpm = calc_hr
                
                # Determine if a newly detected peak just occurred (e.g. within the last 3 frames to allow for computation delay)
                if len(hr_peaks) > 0:
                    latest_peak_idx = hr_peaks[-1]
                    # If the peak is near the end of our current buffer and we aren't already flashing
                    if len(g_signal) - latest_peak_idx < 3:
                        if self.pulse_flash_timer <= 0:
                            self.pulse_flash_timer = 10 # Flash for 10 frames (~330ms)
                            
            # Process the flash duration timer
            if self.pulse_flash_timer > 0:
                flash_pulse = True
                self.pulse_flash_timer -= 1
            
            if len(self.rgb_signals) >= self.fps_estimate * 10:
                # For respiration, we can analyze overall brightness changes or a different channel
                # Using the Red channel as it sometimes carries breathing motion artefacts better
                r_signal = np.array([sig[0] for sig in self.rgb_signals])
                r_data = r_signal - np.mean(r_signal)
                
                # Filter Respiration Rate (0.1 Hz to 0.5 Hz -> 6 to 30 breaths/min)
                filtered_rr = self.bandpass_filter(r_data, 0.1, 0.5, self.fps_estimate)
                
                # Find peaks for RR
                rr_peaks, _ = find_peaks(filtered_rr, distance=self.fps_estimate*2)
                
                rr_duration = len(r_signal) / self.fps_estimate
                calc_rr = (len(rr_peaks) / rr_duration) * 60
                
                if 8 < calc_rr < 30:
                    rr_bpm = calc_rr

            # 5. Visualization (Dashboard Base)
            # We don't draw the overlay here anymore, we'll build the dashboard in the main loop
            # so we can return both the original and magnified frames cleanly.
            
            return magnified_frame, mask, mean_rgb, hr_bpm, rr_bpm, flash_pulse
            
        else:
            # Return original frame and empty mask if no face detected
            return magnified_frame, np.zeros(frame.shape[:2], dtype=np.uint8), (0.0, 0.0, 0.0), 0, 0, False


def main():
    monitor = HealthMonitorRPPG()
    
    # Use OpenCV for video capture
    cap = cv2.VideoCapture(0)
    
    # Try to set framerate to ~30 FPS
    cap.set(cv2.CAP_PROP_FPS, 30)
    
    print("Starting Contactless Health Monitoring (rPPG)...")
    print("Press 'ESC' to exit.")

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
            
        # Flip the frame horizontally for a selfie-view display
        frame = cv2.flip(frame, 1)
        
        # Run the processing pipeline
        magnified_frame, mask, mean_rgb, hr_bpm, rr_bpm, flash_pulse = monitor.process_frame(frame)
        
        # --- Dashboard Creation ---
        # 1. Prepare Original Frame with ROI Overlay
        original_display = frame.copy()
        
        # Draw green mask overlay on original
        overlay_orig = np.zeros_like(original_display)
        if mask is not None and np.sum(mask) > 0:
            overlay_orig[mask == 255] = [0, 255, 0]
            original_display = cv2.addWeighted(original_display, 0.8, overlay_orig, 0.2, 0)
        
        # Add labels to the top of each feed
        cv2.putText(original_display, "Normal Feed", (20, 30), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
                    
        # 2. Prepare Magnified Frame
        magnified_display = magnified_frame.copy()
        cv2.putText(magnified_display, "EVM Magnified (x10)", (20, 30), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 165, 255), 2)
        
        # 3. Concatenate side-by-side
        dashboard = cv2.hconcat([original_display, magnified_display])
        
        # --- HUD Elements ---
        # Show values on the output frame (Dashboard)
        hud_color = (255, 255, 255)
        if mean_rgb != (0.0, 0.0, 0.0):
            # Print Signal values
            cv2.putText(dashboard, f"R: {mean_rgb[0]:.1f} G: {mean_rgb[1]:.1f} B: {mean_rgb[2]:.1f}", 
                        (20, dashboard.shape[0] - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, hud_color, 2)
                        
            # Heart Rate
            if hr_bpm > 0:
                cv2.putText(dashboard, f"Heart Rate: {int(hr_bpm)} BPM", 
                            (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
                
                # Flash the heartbeat indicator
                if flash_pulse:
                    cv2.putText(dashboard, "Pulse Detected <3", 
                                (20, 160), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 3)
            else:
                cv2.putText(dashboard, f"Heart Rate: Collecting...", 
                            (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
                            
            # Respiration
            if rr_bpm > 0:
                cv2.putText(dashboard, f"Respiration: {int(rr_bpm)} /min", 
                            (20, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 0, 0), 2)
            else:
                cv2.putText(dashboard, f"Respiration: Collecting...", 
                            (20, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
        
        # Display the results
        cv2.imshow("Contactless rPPG Dashboard", dashboard)
        
        # Provide a small mask debug view if needed
        # cv2.imshow("Skin Mask", mask) 
        
        # Exit on ESC key
        if cv2.waitKey(1) & 0xFF == 27:
            break
            
    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()