import os
import cv2
import time
import gradio as gr
import numpy as np
import threading
import datetime

from collections import deque
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import img_to_array

from alerts import (
    send_email_with_all_photos,
    send_sms_alert,
    make_phone_call_alert
)

from identify import (
    setup_known_faces,
    identify_and_crop_faces,
    calculate_blurriness
)


# ---------------- CONFIGURATION ----------------

MODEL_PATH = "violence_detection_model_advanced.h5"

IMAGE_SIZE = 224
CONFIDENCE_THRESHOLD = 0.85
ALERT_COOLDOWN_SECONDS = 3

PREDICTION_QUEUE_LENGTH = 15
EVIDENCE_BUFFER_LENGTH = 30

MIN_FACE_SIZE = 60
MIN_BLUR_SCORE = 50.0


# ---------------- LOAD MODEL ----------------

print("[INFO] Loading violence detection model...")

model = load_model(MODEL_PATH)

known_encodings, known_names = setup_known_faces()

print("[SUCCESS] Model loaded.")


# ---------------- ALERT HANDLING ----------------

last_alert_time = 0
alert_lock = threading.Lock()


def process_alerts(frame_buffer):

    best_faces = {}
    best_overall_frame = None
    highest_blur_score = -1

    for frame in frame_buffer:

        if frame is None:
            continue

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        frame_blur = cv2.Laplacian(
            gray, cv2.CV_64F
        ).var()

        if frame_blur > highest_blur_score:
            highest_blur_score = frame_blur
            best_overall_frame = frame.copy()

        rgb_frame = cv2.cvtColor(
            frame, cv2.COLOR_BGR2RGB
        )

        try:
            known_data, unknown_crops = identify_and_crop_faces(
                rgb_frame,
                known_encodings,
                known_names
            )
        except Exception as error:
            print("[FACE ERROR]", error)
            continue

        for person in known_data:

            name = person.get("name", "unknown")
            crop = person.get("crop")

            if crop is None:
                continue

            blur = calculate_blurriness(crop)

            if crop.shape[0] < MIN_FACE_SIZE or blur < MIN_BLUR_SCORE:
                continue

            if name not in best_faces or blur > best_faces[name]["quality"]:
                best_faces[name] = {
                    "crop": crop,
                    "quality": blur
                }

        for index, crop in enumerate(unknown_crops):

            if crop is None:
                continue

            blur = calculate_blurriness(crop)

            if crop.shape[0] < MIN_FACE_SIZE or blur < MIN_BLUR_SCORE:
                continue

            key = f"unknown_{index}"

            if key not in best_faces or blur > best_faces[key]["quality"]:
                best_faces[key] = {
                    "crop": crop,
                    "quality": blur
                }

    final_known_data = []
    final_unknown_crops = []

    for key, data in best_faces.items():

        # alerts.py expects BGR image arrays.
        crop_bgr = cv2.cvtColor(
            data["crop"], cv2.COLOR_RGB2BGR
        )

        if key.startswith("unknown_"):
            final_unknown_crops.append(crop_bgr)
        else:
            final_known_data.append({
                "name": key,
                "crop": crop_bgr
            })

    timestamp = datetime.datetime.now().strftime(
        "%Y-%m-%d %H:%M:%S"
    )

    subject = "URGENT: Violence Detected!"
    sms_body = f"ALERT: Violence detected at {timestamp}."
    email_body = f"Violence detected at {timestamp}."

    if best_overall_frame is None:
        print("[WARNING] No evidence frame available.")
        return

    try:
        make_phone_call_alert()
    except Exception as error:
        print("[CALL ERROR]", error)

    try:
        send_sms_alert(sms_body)
    except Exception as error:
        print("[SMS ERROR]", error)

    try:
        send_email_with_all_photos(
            subject,
            email_body,
            best_overall_frame,
            final_known_data,
            final_unknown_crops
        )
    except Exception as error:
        print("[EMAIL ERROR]", error)


# ---------------- BROWSER WEBCAM DETECTION ----------------

def detect_frame(frame, state):

    global last_alert_time

    if frame is None:
        return None, "Waiting for webcam...", state

    if state is None:
        state = {}

    predictions = state.get("predictions", [])
    evidence = state.get("evidence", [])

    # Browser webcam frames are RGB.
    frame_bgr = cv2.cvtColor(
        frame, cv2.COLOR_RGB2BGR
    )

    # Model preprocessing
    resized = cv2.resize(
        frame_bgr,
        (IMAGE_SIZE, IMAGE_SIZE)
    )

    frame_array = img_to_array(resized) / 255.0
    frame_array = np.expand_dims(frame_array, axis=0)

    prediction = float(
        model.predict(frame_array, verbose=0)[0][0]
    )

    predictions.append(prediction)
    predictions = predictions[-PREDICTION_QUEUE_LENGTH:]

    avg_prediction = float(np.mean(predictions))

    # Keep evidence frames
    evidence_frame = frame_bgr.copy()

    if evidence_frame.shape[1] > 640:
        scale = 640 / evidence_frame.shape[1]
        new_height = int(evidence_frame.shape[0] * scale)

        evidence_frame = cv2.resize(
            evidence_frame,
            (640, new_height)
        )

    evidence.append(evidence_frame)
    evidence = evidence[-EVIDENCE_BUFFER_LENGTH:]

    violence_active = state.get("violence_active", False)

    output_frame = frame.copy()

    if avg_prediction > CONFIDENCE_THRESHOLD:

        label = f"VIOLENCE ({avg_prediction * 100:.1f}%)"
        color = (255, 0, 0)
        status = label

        if not violence_active:

            with alert_lock:

                current_time = time.time()

                if current_time - last_alert_time > ALERT_COOLDOWN_SECONDS:

                    last_alert_time = current_time

                    alert_thread = threading.Thread(
                        target=process_alerts,
                        args=(list(evidence),),
                        daemon=True
                    )

                    alert_thread.start()

                    print("[INFO] Violence alert started.")

        violence_active = True

    else:

        label = f"NON-VIOLENCE ({(1 - avg_prediction) * 100:.1f}%)"
        color = (0, 255, 0)
        status = label

        violence_active = False

    cv2.putText(
        output_frame,
        label,
        (10, 35),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        color,
        2
    )

    new_state = {
        "predictions": predictions,
        "evidence": evidence,
        "violence_active": violence_active
    }

    return output_frame, status, new_state


# ---------------- WEB INTERFACE ----------------

with gr.Blocks(title="Violence Detection System") as demo:

    gr.Markdown(
        """
        # Violence Detection System

        Real-time violence detection using a trained deep learning model.

        Allow webcam access to start detection.
        """
    )

    state = gr.State({
        "predictions": [],
        "evidence": [],
        "violence_active": False
    })

    with gr.Row():

        webcam = gr.Image(
            sources=["webcam"],
            type="numpy",
            label="Live Webcam"
        )

        output = gr.Image(
            label="Detection Result"
        )

    status = gr.Textbox(
        label="Detection Status",
        value="Waiting for webcam...",
        interactive=False
    )

    webcam.stream(
        fn=detect_frame,
        inputs=[webcam, state],
        outputs=[output, status, state],
        stream_every=0.3,
        concurrency_limit=1
    )


# ---------------- START SERVER ----------------

if __name__ == "__main__":

    port = int(os.environ.get("PORT", 7860))

    demo.queue().launch(
        server_name="0.0.0.0",
        server_port=port
    )
