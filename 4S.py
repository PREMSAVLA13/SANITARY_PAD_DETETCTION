"""
STEP 4 — REAL-TIME CAMERA DETECTION WITH GRADCAM BOX
======================================================
Opens your webcam, detects PAD vs NO_PAD in real time,
and draws a bounding box around the pad using GradCAM.

Press  Q  to quit.

HOW TO RUN:
    python 4S.py

REQUIRES:
    pip install opencv-python tensorflow numpy
"""

import os
import cv2
import numpy as np
import tensorflow as tf

# ── CONFIG ─────────────────────────────────────────────────────────────────
MODEL_PATH  = "best_model.keras"
IMG_SIZE    = (224, 224)
THRESHOLD   = 0.5        # probability above this = PAD detected
CAMERA_ID   = 0          # 0 = default webcam, change to 1 if wrong camera opens
BOX_THRESH  = 0.4        # GradCAM sensitivity (0.0–1.0, lower = bigger box)
# ───────────────────────────────────────────────────────────────────────────

print("=" * 55)
print("  STEP 4 — REAL-TIME CAMERA DETECTION + GRADCAM")
print("=" * 55)

# ── LOAD MODEL ─────────────────────────────────────────────────────────────
print(f"\n  Loading model: {MODEL_PATH} ...")
model = tf.keras.models.load_model(MODEL_PATH)
print("  Model loaded successfully!")

# ── FIND LAST CONV LAYER FOR GRADCAM ───────────────────────────────────────
last_conv_layer = None
for layer in reversed(model.layers):
    if isinstance(layer, tf.keras.layers.Conv2D):
        last_conv_layer = layer.name
        break

if last_conv_layer is None:
    for name in ["top_conv", "block14_sepconv2_act", "conv5_block3_out", "block_16_project"]:
        try:
            model.get_layer(name)
            last_conv_layer = name
            break
        except:
            continue

print(f"  GradCAM layer: {last_conv_layer}")

# ── LOAD CLASS NAMES ───────────────────────────────────────────────────────
class_names = {}
if os.path.exists("class_names.txt"):
    with open("class_names.txt") as f:
        for line in f:
            idx, name = line.strip().split(":")
            class_names[int(idx)] = name
else:
    class_names = {0: "NO_PAD", 1: "PAD"}

print(f"  Classes: {class_names}")

# ── GRADCAM FUNCTION ────────────────────────────────────────────────────────
def get_gradcam_box(model, img_array, last_conv_layer_name, frame_shape):
    try:
        grad_model = tf.keras.models.Model(
            inputs  = model.inputs,
            outputs = [model.get_layer(last_conv_layer_name).output, model.output]
        )
        with tf.GradientTape() as tape:
            conv_outputs, predictions = grad_model(img_array)
            loss = predictions[:, 0]

        grads        = tape.gradient(loss, conv_outputs)
        pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
        conv_outputs = conv_outputs[0]
        heatmap      = conv_outputs @ pooled_grads[..., tf.newaxis]
        heatmap      = tf.squeeze(heatmap).numpy()

        heatmap = np.maximum(heatmap, 0)
        if heatmap.max() == 0:
            return None
        heatmap /= heatmap.max()

        fh, fw = frame_shape[:2]
        heatmap_resized = cv2.resize(heatmap, (fw, fh))

        _, binary = cv2.threshold(
            (heatmap_resized * 255).astype(np.uint8),
            int(BOX_THRESH * 255),
            255,
            cv2.THRESH_BINARY
        )

        coords = cv2.findNonZero(binary)
        if coords is None:
            return None

        x, y, w, h = cv2.boundingRect(coords)
        return (x, y, x + w, y + h)

    except Exception:
        return None


# ── OPEN CAMERA ─────────────────────────────────────────────────────────────
cap = cv2.VideoCapture(CAMERA_ID)

if not cap.isOpened():
    print("\n  ERROR: Could not open camera!")
    print("     Try changing CAMERA_ID to 1 at the top of the script.")
    exit()

print("\n  Camera opened! Hold a PAD in front of the camera.")
print("  Press  Q  to quit.\n")

# ── SMOOTHING ──────────────────────────────────────────────────────────────
conf_history = []
SMOOTH_N     = 5

# ── MAIN LOOP ───────────────────────────────────────────────────────────────
while True:
    ret, frame = cap.read()
    if not ret:
        print("  Failed to grab frame. Exiting.")
        break

    fh, fw = frame.shape[:2]

    # Preprocess
    rgb        = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    resized    = cv2.resize(rgb, IMG_SIZE)
    normalized = resized.astype("float32") / 255.0
    input_arr  = np.expand_dims(normalized, axis=0)

    # Predict
    prob       = model.predict(input_arr, verbose=0)[0][0]
    pred_idx   = 1 if prob >= THRESHOLD else 0
    label      = class_names[pred_idx]
    confidence = prob if pred_idx == 1 else 1 - prob

    # Smooth confidence
    conf_history.append(confidence)
    if len(conf_history) > SMOOTH_N:
        conf_history.pop(0)
    smooth_conf = np.mean(conf_history)

    # Colors
    PAD_COLOR   = (0, 60, 255)
    NOPAD_COLOR = (0, 200, 80)
    color = PAD_COLOR if pred_idx == 1 else NOPAD_COLOR

    # ── GRADCAM BOX (PAD only) ─────────────────────────────────────────────
    if pred_idx == 1 and last_conv_layer is not None:
        box = get_gradcam_box(model, input_arr, last_conv_layer, frame.shape)
        if box is not None:
            x1, y1, x2, y2 = box

            # Main bounding box
            cv2.rectangle(frame, (x1, y1), (x2, y2), PAD_COLOR, 2)

            # Corner accents
            cl, ct = 20, 4
            for cx, cy, dx, dy in [(x1,y1,1,1),(x2,y1,-1,1),(x1,y2,1,-1),(x2,y2,-1,-1)]:
                cv2.line(frame, (cx, cy), (cx + dx*cl, cy), PAD_COLOR, ct)
                cv2.line(frame, (cx, cy), (cx, cy + dy*cl), PAD_COLOR, ct)

            # Label above box
            box_label = f"PAD  {smooth_conf*100:.1f}%"
            (tw, th), _ = cv2.getTextSize(box_label, cv2.FONT_HERSHEY_SIMPLEX, 0.65, 2)
            cv2.rectangle(frame, (x1, y1 - th - 12), (x1 + tw + 10, y1), PAD_COLOR, -1)
            cv2.putText(frame, box_label, (x1 + 5, y1 - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255,255,255), 2, cv2.LINE_AA)

    # ── TOP STATUS BAR ─────────────────────────────────────────────────────
    bar_h   = 65
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (fw, bar_h), (15, 15, 15), -1)
    cv2.addWeighted(overlay, 0.78, frame, 0.22, 0, frame)

    # Status dot + label
    cv2.circle(frame, (28, 33), 10, color, -1)
    cv2.putText(frame, label, (50, 46),
                cv2.FONT_HERSHEY_SIMPLEX, 1.3, color, 3, cv2.LINE_AA)

    # Confidence bar (top right)
    bx1, by1 = fw - 215, 15
    bx2, by2 = fw - 15,  38
    fill = int((bx2 - bx1) * smooth_conf)
    cv2.rectangle(frame, (bx1, by1), (bx2, by2), (55, 55, 55), -1)
    cv2.rectangle(frame, (bx1, by1), (bx1 + fill, by2), color, -1)
    cv2.rectangle(frame, (bx1, by1), (bx2, by2), (120,120,120), 1)
    cv2.putText(frame, f"Confidence: {smooth_conf*100:.1f}%",
                (bx1, by2 + 16),
                cv2.FONT_HERSHEY_SIMPLEX, 0.48, (190,190,190), 1, cv2.LINE_AA)

    # Bottom hint
    cv2.putText(frame, "Press Q to quit", (10, fh - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (130,130,130), 1, cv2.LINE_AA)

    cv2.imshow("PAD Detector", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        print("\n  Quitting...")
        break

# ── CLEANUP ─────────────────────────────────────────────────────────────────
cap.release()
cv2.destroyAllWindows()
print("  Camera closed. Done!")