import cv2
import numpy as np
from ultralytics import YOLO

def find_kick_frame(video_path, output_frame="sample_frame.jpg", manual_verify=True):
    # Use a higher imgsz so the tiny football is detected reliably
    model = YOLO("yolov8n.pt")
    cap = cv2.VideoCapture(video_path)

    frames_meta = []
    frame_idx = 0
    ball_detected_count = 0

    print("Scanning video for players and ball...")
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        # imgsz=1280 helps catch the small ball in wide broadcast angles
        results = model(frame, classes=[0, 32], conf=0.25, imgsz=1280, verbose=False)[0]
        boxes = results.boxes.xyxy.cpu().numpy()
        cls_ids = results.boxes.cls.cpu().numpy()
        confs = results.boxes.conf.cpu().numpy()

        ball_center = None
        best_ball_conf = 0
        feet = []

        for box, cls_id, conf in zip(boxes, cls_ids, confs):
            x1, y1, x2, y2 = box
            if int(cls_id) == 32:
                # Take the highest-confidence ball in the frame
                if conf > best_ball_conf:
                    best_ball_conf = conf
                    ball_center = np.array([(x1 + x2) / 2, (y1 + y2) / 2])
            else:
                feet.append(np.array([(x1 + x2) / 2, y2]))

        if ball_center is not None:
            ball_detected_count += 1

        frames_meta.append((frame_idx, ball_center, feet))
        frame_idx += 1

    print(f"Total frames: {frame_idx} | Ball detected in: {ball_detected_count} frames")

    # Score frames: high change in ball velocity vector + player foot nearby
    scores = []
    for i in range(2, len(frames_meta) - 2):
        _, b_curr, feet = frames_meta[i]
        b_prev = frames_meta[i - 2][1]
        b_next = frames_meta[i + 2][1]

        if b_curr is None or b_prev is None or b_next is None or not feet:
            continue

        min_foot_dist = min(np.linalg.norm(b_curr - f) for f in feet)
        # Only consider moments where a player's foot is actually close to the ball
        if min_foot_dist > 80:
            continue

        v_before = b_curr - b_prev
        v_after = b_next - b_curr
        # Vector magnitude difference catches BOTH speed spikes AND direction changes
        delta_v = np.linalg.norm(v_after - v_before)

        score = delta_v / (min_foot_dist + 15.0)
        scores.append((score, i))

    scores.sort(reverse=True, key=lambda x: x[0])

    if scores:
        best_frame = scores[0][1]
        print(f"Top candidate frames: {[f for _, f in scores[:5]]}")
    else:
        best_frame = frame_idx // 2
        print("Could not find a clear kick point; defaulting to middle frame.")

    # Optional interactive scrubber so you can verify or adjust by a few frames
    if manual_verify:
        curr_idx = best_frame
        while True:
            cap.set(cv2.CAP_PROP_POS_FRAMES, curr_idx)
            ret, frame = cap.read()
            if not ret:
                break

            display = frame.copy()
            cv2.putText(
                display,
                f"Frame #{curr_idx}/{frame_idx-1} | A/D: +/-1 | W/S: +/-5 | Enter: Confirm",
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 255),
                2,
            )
            cv2.imshow("Verify Kick-Point Frame", display)
            key = cv2.waitKey(0) & 0xFF

            if key in (13, 32):  # Enter or Space to confirm
                best_frame = curr_idx
                break
            elif key == ord('a'):
                curr_idx = max(0, curr_idx - 1)
            elif key == ord('d'):
                curr_idx = min(frame_idx - 1, curr_idx + 1)
            elif key == ord('w'):
                curr_idx = min(frame_idx - 1, curr_idx + 5)
            elif key == ord('s'):
                curr_idx = max(0, curr_idx - 5)

        cv2.destroyAllWindows()

    # Save the confirmed frame
    cap.set(cv2.CAP_PROP_POS_FRAMES, best_frame)
    ret, frame = cap.read()
    if ret:
        cv2.imwrite(output_frame, frame)
        print(f"Confirmed kick-point frame: #{best_frame} saved to {output_frame}")
    cap.release()

if __name__ == "__main__":
    find_kick_frame("clip.mp4")