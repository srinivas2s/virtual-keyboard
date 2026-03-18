import cv2
import mediapipe as mp
import numpy as np

# Initialize mediapipe
mpHands = mp.solutions.hands
hands = mpHands.Hands(max_num_hands=1,
                      min_detection_confidence=0.7,
                      min_tracking_confidence=0.7)

mpDraw = mp.solutions.drawing_utils

cap = cv2.VideoCapture(0)

# Keyboard layout
keys = list("QWERTYUIOPASDFGHJKLZXCVBNM")
typed_text = ""
press_delay = 0

while True:
    success, frame = cap.read()
    frame = cv2.flip(frame, 1)

    h, w, _ = frame.shape

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands.process(rgb)

    index_x, index_y = 0, 0

    # Detect hand
    if result.multi_hand_landmarks:
        for handLms in result.multi_hand_landmarks:
            mpDraw.draw_landmarks(frame, handLms,
                                  mpHands.HAND_CONNECTIONS)

            # Index finger tip (landmark 8)
            index_x = int(handLms.landmark[8].x * w)
            index_y = int(handLms.landmark[8].y * h)

            cv2.circle(frame, (index_x, index_y),
                       10, (0, 0, 255), -1)

    # Transparent keyboard overlay
    overlay = frame.copy()

    key_w, key_h = 60, 60

    for i, key in enumerate(keys):
        row = i // 10
        col = i % 10

        x = 20 + col * key_w
        y = 300 + row * key_h

        # finger over key
        if x < index_x < x+key_w and y < index_y < y+key_h:
            cv2.rectangle(overlay, (x, y),
                          (x+key_w, y+key_h), (0,255,0), -1)

            press_delay += 1

            if press_delay > 12:
                typed_text += key
                press_delay = 0
        else:
            cv2.rectangle(overlay, (x, y),
                          (x+key_w, y+key_h), (255,255,255), 2)

        cv2.putText(overlay, key, (x+15, y+40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1, (255,255,255), 2)

    # Transparency effect
    frame = cv2.addWeighted(overlay, 0.4, frame, 0.6, 0)

    # Show typed text
    cv2.rectangle(frame, (20,20), (650,80), (0,0,0), -1)
    cv2.putText(frame, typed_text, (30,65),
                cv2.FONT_HERSHEY_SIMPLEX,
                1, (0,255,255), 2)

    cv2.imshow("Virtual AI Keyboard", frame)

    if cv2.waitKey(1) == 27:  # ESC
        break

cap.release()
cv2.destroyAllWindows()