import sys

SRC = r'd:\aiml model training\open cv 1\c.py'

with open(SRC, 'r', encoding='utf-8') as f:
    lines = f.readlines()

# Find the line where  def main():  starts
main_start = None
for i, l in enumerate(lines):
    if l.strip() == 'def main():':
        main_start = i
        break

if main_start is None:
    print("ERROR: could not find 'def main():'")
    sys.exit(1)

kept = lines[:main_start]

NEW_CODE = r'''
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
'''

with open(SRC, 'w', encoding='utf-8') as f:
    f.writelines(kept)
    f.write(NEW_CODE)

print(f"SUCCESS: wrote {len(kept)} kept lines + new dashboard code")
