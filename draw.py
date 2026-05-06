import cv2
import mediapipe as mp
import numpy as np

colors = {
    "red":       (0, 0, 255),
    "green":     (0, 255, 0),
    "blue":      (255, 0, 0),
    "cyan":      (255, 255, 0),
    "white":     (255, 255, 255),
    "black":     (0, 0, 0),
    "orange":    (0, 165, 255),
    "graphite":  (80, 80, 80), 
    "btn_bg":    (40, 40, 200),
    "btn_hover": (80, 80, 255)
}

# MediaPipe
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(max_num_hands=1, min_detection_confidence=0.8, min_tracking_confidence=0.8)

canvas = None
prev_x, prev_y = 0, 0

# Turing Parameter
PINCH_THRESHOLD = 40 # ระยะห่างนิ้ว
ALPHA_SMOOTH    = 0.3 # ความ smooth ของการวาด

# ตัวแปร Smoothing
s_ix, s_iy, s_tx, s_ty = 0, 0, 0, 0

# Camera
cap = cv2.VideoCapture(1)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

while cap.isOpened():
    success, frame = cap.read()
    if not success: continue

    frame = cv2.flip(frame, 1)
    if canvas is None:
        canvas = np.zeros_like(frame)

    h, w, c = frame.shape
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(rgb_frame)

    # ปุ่ม clear
    BTN_W, BTN_H = 150, 70               # กว้าง 150, สูง 70 พิกเซล
    BTN_X1, BTN_Y1 = w - BTN_W - 20, 20  # ห่างจากขอบขวา 20, ขอบบน 20
    BTN_X2, BTN_Y2 = w - 20, 20 + BTN_H
    
    # สถานะปุ่มเริ่มต้น
    current_btn_color = colors["btn_bg"]

    if results.multi_hand_landmarks:
        for hand_lms in results.multi_hand_landmarks:
            thumb_tip = hand_lms.landmark[4]
            index_tip = hand_lms.landmark[8]

            ix, iy = int(index_tip.x * w), int(index_tip.y * h)
            tx, ty = int(thumb_tip.x * w), int(thumb_tip.y * h)

            # Smoothing 
            if s_ix == 0:
                s_ix, s_iy, s_tx, s_ty = ix, iy, tx, ty
            else:
                s_ix = int(ix * ALPHA_SMOOTH + s_ix * (1 - ALPHA_SMOOTH))
                s_iy = int(iy * ALPHA_SMOOTH + s_iy * (1 - ALPHA_SMOOTH))
                s_tx = int(tx * ALPHA_SMOOTH + s_tx * (1 - ALPHA_SMOOTH))
                s_ty = int(ty * ALPHA_SMOOTH + s_ty * (1 - ALPHA_SMOOTH))

            distance = np.hypot(s_ix - s_tx, s_iy - s_ty)

            # Hover State เช็คว่านิ้วอยู่ตรงปุ่ม Clear หรือไม่
            is_hovering_btn = (BTN_X1 < s_ix < BTN_X2) and (BTN_Y1 < s_iy < BTN_Y2)

            if is_hovering_btn:
                current_btn_color = colors["btn_hover"] # เปลี่ยนสีปุ่มให้สว่างขึ้นเวลานิ้วชี้ไปโดน

            # UI วงกลมตรงนิ้ว
            cv2.circle(frame, (s_ix, s_iy), 8, colors["cyan"], cv2.FILLED)
            cv2.circle(frame, (s_tx, s_ty), 8, colors["orange"], cv2.FILLED)
            cv2.putText(frame, f"Dist: {int(distance)}", (s_ix + 20, s_iy - 20), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, colors["white"], 2)

            # Distance Condition
            if distance > PINCH_THRESHOLD:
                # Status Drawing
                cv2.putText(frame, "Status: DRAWING", (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, colors["green"], 2)
                
                if prev_x != 0 and prev_y != 0 and not is_hovering_btn:
                    # Pen
                    cv2.line(canvas, (prev_x, prev_y), (s_ix, s_iy), colors["green"], 2, cv2.LINE_AA)

                prev_x, prev_y = s_ix, s_iy
            else:
                # Status Not Drawing
                cv2.putText(frame, "Status: NOT DRAWING", (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, colors["red"], 2)
                
                # Condition "คลิกปุ่ม CLEAR"
                if is_hovering_btn:
                    canvas = np.zeros_like(frame) # ลบรูปทั้งหมดทิ้ง
                    cv2.putText(frame, "CLEARED!", (BTN_X1, BTN_Y2 + 30), cv2.FONT_HERSHEY_SIMPLEX, 1, colors["green"], 2)

                prev_x, prev_y = 0, 0

    # วาดปุ่ม CLEAR ทับลงบนเฟรมกล้อง
    cv2.rectangle(frame, (BTN_X1, BTN_Y1), (BTN_X2, BTN_Y2), current_btn_color, cv2.FILLED)
    cv2.rectangle(frame, (BTN_X1, BTN_Y1), (BTN_X2, BTN_Y2), colors["white"], 2) # ขอบปุ่ม
    cv2.putText(frame, "CLEAR", (BTN_X1 + 25, BTN_Y1 + 45), cv2.FONT_HERSHEY_SIMPLEX, 1, colors["white"], 2)

    # รวมภาพ + opacity ของปากกา
    opacity = 0.8
    frame_combined = cv2.addWeighted(frame, 1, canvas, opacity, 0)
    cv2.imshow("Pencil Hand Drawing", frame_combined)

    key = cv2.waitKey(1)
    if key & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()