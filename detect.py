import cv2
import numpy as np
import time

try:
    import tflite_runtime.interpreter as tflite
except ImportError:
    import tensorflow.lite as tflite

# Load TFLite model
MODEL_PATH = "best_float16.tflite"
interpreter = tflite.Interpreter(model_path=MODEL_PATH)
interpreter.allocate_tensors()

# Get model input & output details
input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()

# Video Capture (USB Webcam)
cap = cv2.VideoCapture(0)

# Model input size (YOLO TFLite usually 640×640)
IMG_SIZE = 640


def preprocess(frame):
    img = cv2.resize(frame, (IMG_SIZE, IMG_SIZE))
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)  # Convert BGR to RGB
    img = img.astype(np.float32)
    img = img / 255.0  # Normalization (0-1)
    img = np.expand_dims(img, axis=0)
    return img


print("Starting real-time detection... Press 'q' to quit.", flush=True)

while True:
    ret, frame = cap.read()
    if not ret:
        print("Webcam not found!", flush=True)
        break

    # Preprocess input
    input_data = preprocess(frame)

    # Run inference
    interpreter.set_tensor(input_details[0]["index"], input_data)
    interpreter.invoke()

    # YOLO output: (1, 6, 8400) -> squeeze to (6, 8400)
    predictions = interpreter.get_tensor(output_details[0]["index"])[0]

    # Transpose to (8400, 6)
    predictions = predictions.T

    boxes = []
    confidences = []
    class_ids = []

    # Get frame dimensions for scaling
    h_img, w_img, _ = frame.shape

    # Scale factors
    x_scale = w_img / IMG_SIZE
    y_scale = h_img / IMG_SIZE

    for pred in predictions:
        # pred: [x, y, w, h, score_class0, score_class1]
        scores = pred[4:]
        class_id = np.argmax(scores)
        confidence = scores[class_id]

        if confidence > 0.5:  # Threshold
            x, y, w, h = pred[:4]

            # Check if coordinates are normalized (0-1)
            # If x is small (< 2.0), assume normalized
            if x < 2.0 and w < 2.0:
                # Normalized coordinates (0-1) -> Scale by frame dimensions
                left = int((x - w / 2) * w_img)
                top = int((y - h / 2) * h_img)
                width = int(w * w_img)
                height = int(h * h_img)
            else:
                # Pixel coordinates relative to IMG_SIZE (640) -> Scale by ratio
                left = int((x - w / 2) * x_scale)
                top = int((y - h / 2) * y_scale)
                width = int(w * x_scale)
                height = int(h * y_scale)

            boxes.append([left, top, width, height])
            confidences.append(float(confidence))
            class_ids.append(class_id)

    # Apply NMS
    indices = cv2.dnn.NMSBoxes(boxes, confidences, 0.5, 0.45)

    if len(indices) > 0:
        for i in indices.flatten():
            x, y, w, h = boxes[i]
            score = confidences[i]
            cls = class_ids[i]

            label = "Ripe" if cls == 0 else "Unripe"
            color = (0, 255, 0) if cls == 0 else (0, 0, 255)

            cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
            cv2.putText(
                frame,
                f"{label} {score:.2f}",
                (x, y - 5),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                color,
                2,
            )

    cv2.imshow("Tomato Ripeness Detection (Live)", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
