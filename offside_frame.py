import cv2
import numpy as np
from sklearn.cluster import KMeans
from ultralytics import YOLO

# --- CONFIG ---
USE_POSE = False         # Kept False by default; yolov8s.pt detects distant broadcast players more reliably
ATTACK_RIGHT = True      # True = attackers moving left->right; press 'F' to toggle

# Global state for mouse callbacks
cal_points = []
ui_state = {
    "boxes": [],
    "team_labels": [],   # 0 = Defender, 1 = Attacker, -1 = Ref/GK/Ignore
    "changed": False,
}

def cal_mouse_callback(event, x, y, flags, param):
    if event == cv2.EVENT_LBUTTONDOWN and len(cal_points) < 2:
        cal_points.append([x, y])
        cv2.circle(param, (x, y), 6, (0, 255, 255), -1)
        if len(cal_points) == 2:
            cv2.line(param, tuple(cal_points[0]), tuple(cal_points[1]), (0, 255, 255), 2)
        cv2.imshow("Click 2 Points on a Vertical Pitch Line", param)

def main_mouse_callback(event, x, y, flags, param):
    """Click inside any player box to cycle: Defender (0) -> Attacker (1) -> Ignore (-1)."""
    if event == cv2.EVENT_LBUTTONDOWN:
        for i, (x1, y1, x2, y2) in enumerate(ui_state["boxes"]):
            if x1 <= x <= x2 and y1 <= y <= y2:
                curr = ui_state["team_labels"][i]
                ui_state["team_labels"][i] = 1 if curr == 0 else (-1 if curr == 1 else 0)
                ui_state["changed"] = True
                break

def get_line_vector(frame):
    global cal_points
    cal_points = []
    clone = frame.copy()
    cv2.imshow("Click 2 Points on a Vertical Pitch Line", clone)
    cv2.setMouseCallback("Click 2 Points on a Vertical Pitch Line", cal_mouse_callback, clone)
    print("Click 2 points along a vertical pitch line (e.g., 18-yard box), then press any key.")
    cv2.waitKey(0)
    cv2.destroyAllWindows()

    if len(cal_points) != 2:
        raise ValueError("You must click exactly 2 points.")

    p1 = np.array(cal_points[0], dtype=np.float64)
    p2 = np.array(cal_points[1], dtype=np.float64)
    if p2[1] < p1[1]:
        p1, p2 = p2, p1
    return p1, p2

def extract_jersey_color(frame, box):
    x1, y1, x2, y2 = map(int, box)
    w, h = x2 - x1, y2 - y1
    torso = frame[int(y1 + 0.18 * h):int(y1 + 0.52 * h), int(x1 + 0.25 * w):int(x2 - 0.25 * w)]
    if torso.size == 0:
        return None
    hsv = cv2.cvtColor(torso, cv2.COLOR_BGR2HSV)
    grass_mask = (hsv[:, :, 0] >= 35) & (hsv[:, :, 0] <= 85) & (hsv[:, :, 1] >= 40)
    non_grass = hsv[~grass_mask]
    if len(non_grass) < 10:
        return np.median(hsv.reshape(-1, 3), axis=0)
    return np.median(non_grass, axis=0)

def classify_teams(frame, boxes):
    colors, valid_indices = [], []
    for i, box in enumerate(boxes):
        c = extract_jersey_color(frame, box)
        if c is not None:
            colors.append(c)
            valid_indices.append(i)

    colors = np.array(colors)
    n_clusters = min(4, len(colors))
    kmeans = KMeans(n_clusters=n_clusters, n_init=15, random_state=42)
    raw_labels = kmeans.fit_predict(colors)

    unique, counts = np.unique(raw_labels, return_counts=True)
    sorted_clusters = unique[np.argsort(-counts)]
    team_a_id = sorted_clusters[0]
    team_b_id = sorted_clusters[1] if len(sorted_clusters) > 1 else -1

    final_labels = [-1] * len(boxes)
    for idx, r_lbl in zip(valid_indices, raw_labels):
        if r_lbl == team_a_id:
            final_labels[idx] = 0
        elif r_lbl == team_b_id:
            final_labels[idx] = 1
        else:
            final_labels[idx] = -1
    return final_labels

def get_furthest_point(box, kpts, slope, attack_right):
    """
    Returns (x, y) reference point on the player.
    If USE_POSE is on and valid keypoints exist, picks the furthest playable body part
    (nose, shoulders, hips, knees, ankles — excluding wrists/hands).
    Otherwise falls back to bottom-center of bounding box (feet).
    """
    x1, y1, x2, y2 = box
    # Use the leading edge of the box instead of the midpoint
    lead_x = float(x2) if attack_right else float(x1)
    fallback = (lead_x, float(y2))

    if not USE_POSE or kpts is None or len(kpts) == 0:
        return fallback

    valid_ids = [0, 5, 6, 11, 12, 13, 14, 15, 16]
    candidates = []
    for idx in valid_ids:
        kx, ky, conf = kpts[idx]
        if conf > 0.35:
            score_x = kx - ky * slope
            candidates.append((score_x, (float(kx), float(ky))))

    if not candidates:
        return fallback

    best = max(candidates, key=lambda c: c[0]) if attack_right else min(candidates, key=lambda c: c[0])
    return best[1]

def signed_dx_from_line(pt, p1, shift_x, slope):
    """Horizontal pixel distance of pt from the current offside line."""
    line_x_at_y = (p1[0] + shift_x) + (pt[1] - p1[1]) * slope
    return pt[0] - line_x_at_y

def draw_extended_line(img, p1, p2, shift_x=0, color=(0, 255, 0), thickness=2):
    h = img.shape[0]
    dx, dy = p2[0] - p1[0], p2[1] - p1[1]
    if abs(dy) < 1e-5:
        return
    slope = dx / dy
    x_top = int(p1[0] + shift_x + (0 - p1[1]) * slope)
    x_bot = int(p1[0] + shift_x + (h - p1[1]) * slope)
    cv2.line(img, (x_top, 0), (x_bot, h), color, thickness)

def main(image_path):
    global ATTACK_RIGHT
    frame = cv2.imread(image_path)
    if frame is None:
        raise FileNotFoundError(f"Could not load {image_path}")

    model_name = "yolov8s-pose.pt" if USE_POSE else "yolov8s.pt"
    print(f"Loading {model_name} (USE_POSE={USE_POSE})...")
    model = YOLO(model_name)
    results = model(frame, classes=[0], conf=0.18, iou=0.6, imgsz=1280, verbose=False)[0]

    boxes = results.boxes.xyxy.cpu().numpy()
    all_kpts = results.keypoints.data.cpu().numpy() if (USE_POSE and results.keypoints is not None) else [None] * len(boxes)

    print(f"Detected {len(boxes)} players/people.")
    if len(boxes) < 4:
        print("Not enough players detected.")
        return

    p1, p2 = get_line_vector(frame)
    slope = (p2[0] - p1[0]) / (p2[1] - p1[1]) if abs(p2[1] - p1[1]) > 1e-5 else 0.0

    ui_state["boxes"] = boxes
    ui_state["team_labels"] = classify_teams(frame, boxes)

    win_name = "VAR Offside Line Check"
    cv2.namedWindow(win_name)
    cv2.setMouseCallback(win_name, main_mouse_callback)

    shift_x = 0
    while True:
        display = frame.copy()
        worst_attacker_idx = None
        worst_margin = -1e9  # positive = offside

        for i, (x1, y1, x2, y2) in enumerate(boxes):
            lbl = ui_state["team_labels"][i]
            ref_pt = get_furthest_point(boxes[i], all_kpts[i], slope, ATTACK_RIGHT)

            if lbl == 0:
                color = (255, 180, 0)   # Defender (Cyan-Blue)
            elif lbl == 1:
                color = (0, 0, 255)     # Attacker (Red)
                dx = signed_dx_from_line(ref_pt, p1, shift_x, slope)
                margin = dx if ATTACK_RIGHT else -dx
                if margin > worst_margin:
                    worst_margin = margin
                    worst_attacker_idx = i
            else:
                color = (0, 255, 255)   # Ref / GK / Ignored (Yellow)

            cv2.rectangle(display, (int(x1), int(y1)), (int(x2), int(y2)), color, 2)
            if lbl in (0, 1):
                cv2.circle(display, (int(ref_pt[0]), int(ref_pt[1])), 4, color, -1)

        # Draw the movable offside line
        draw_extended_line(display, p1, p2, shift_x=shift_x, color=(0, 255, 0), thickness=2)

        # Verdict badge
        if worst_attacker_idx is not None:
            is_offside = worst_margin > 0
            verdict = f"OFFSIDE (+{worst_margin:.1f} px)" if is_offside else f"ONSIDE ({worst_margin:.1f} px)"
            v_color = (0, 0, 255) if is_offside else (0, 255, 0)
            wx1, wy1, wx2, wy2 = boxes[worst_attacker_idx]
            cv2.rectangle(display, (int(wx1), int(wy1)), (int(wx2), int(wy2)), v_color, 3)
        else:
            verdict, v_color = "NO ATTACKERS", (200, 200, 200)

        # Top HUD text
        dir_txt = "L->R" if ATTACK_RIGHT else "R->L"
        cv2.putText(display, verdict, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, v_color, 3)
        cv2.putText(
            display,
            f"A/D: +/-5px | Q/E: +/-1px | Click Box: Reclassify | T: Swap Teams | F: Dir ({dir_txt}) | S: Save",
            (20, 75),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            2,
        )

        # Color Legend
        legend_items = [
            ((255, 180, 0), "Defender"),       # Cyan-Blue
            ((0, 0, 255),   "Attacker"),       # Red
            ((0, 255, 255), "Ref / GK / Ign"), # Yellow
            ((0, 255, 0),   "Offside Line"),   # Green
        ]
        lx, ly = 20, 105
        for col, label in legend_items:
            cv2.rectangle(display, (lx, ly - 12), (lx + 16, ly + 4), col, -1)
            cv2.putText(display, label, (lx + 22, ly + 2), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
            lx += 165

        cv2.imshow(win_name, display)
        key = cv2.waitKey(30) & 0xFF

        if key == ord('a'):
            shift_x -= 5
        elif key == ord('d'):
            shift_x += 5
        elif key == ord('q'):
            shift_x -= 1
        elif key == ord('e'):
            shift_x += 1
        elif key == ord('t'):
            ui_state["team_labels"] = [
                1 if l == 0 else (0 if l == 1 else -1) for l in ui_state["team_labels"]
            ]
        elif key == ord('f'):
            ATTACK_RIGHT = not ATTACK_RIGHT
        elif key in (ord('s'), 13, 27):
            cv2.imwrite("offside_result.png", display)
            print(f"Saved offside_result.png | Verdict: {verdict}")
            break

    cv2.destroyAllWindows()

if __name__ == "__main__":
    main("sample_frame.jpg")