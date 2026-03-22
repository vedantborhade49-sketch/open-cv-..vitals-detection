import cv2
import numpy as np
import mediapipe as mp
from scipy.signal import find_peaks, butter, filtfilt
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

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
        landmarks = self.detect_face_and_landmarks(frame)
        
        if landmarks:
            # 1. Create mask for ROI
            mask = self.extract_roi(frame, landmarks)
            
            # 2. Extract mean RGB values
            mean_rgb = self.extract_signal(frame, mask)
            
            # 3. Append to time-series
            self.rgb_signals.append(mean_rgb)
            
            # Keep signal list manageable, e.g., last 300 frames (10s at 30 fps)
            if len(self.rgb_signals) > 300:
                self.rgb_signals.pop(0)
                
            # 4. Calculate Vitals History
            hr_bpm = 0
            rr_bpm = 0
            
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

            # 5. Visualization
            output_frame = self.visualize(frame, mask)
            
            return output_frame, mask, mean_rgb, hr_bpm, rr_bpm
            
        else:
            # Return original frame and empty mask if no face detected
            return frame, np.zeros(frame.shape[:2], dtype=np.uint8), (0.0, 0.0, 0.0), 0, 0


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
        output_frame, mask, mean_rgb, hr_bpm, rr_bpm = monitor.process_frame(frame)
        
        # Show values on the output frame
        if mean_rgb != (0.0, 0.0, 0.0):
            cv2.putText(output_frame, f"R: {mean_rgb[0]:.1f} G: {mean_rgb[1]:.1f} B: {mean_rgb[2]:.1f}", 
                        (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
                        
            if hr_bpm > 0:
                cv2.putText(output_frame, f"Heart Rate: {int(hr_bpm)} BPM", 
                            (20, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
            else:
                cv2.putText(output_frame, f"Heart Rate: Collecting...", 
                            (20, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
                            
            if rr_bpm > 0:
                cv2.putText(output_frame, f"Respiration: {int(rr_bpm)} /min", 
                            (20, 110), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 0, 0), 2)
            else:
                cv2.putText(output_frame, f"Respiration: Collecting...", 
                            (20, 110), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
        
        # Display the results
        cv2.imshow("rPPG - ROI Visualization", output_frame)
        cv2.imshow("Skin Mask", mask)
        
        # Exit on ESC key
        if cv2.waitKey(1) & 0xFF == 27:
            break
            
    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()