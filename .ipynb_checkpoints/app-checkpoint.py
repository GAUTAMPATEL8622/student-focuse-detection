# Install dependencies
# pip install transformers torch opencv-python pillow

from transformers import pipeline
import cv2
from PIL import Image

classifier = pipeline(
    "image-classification",
    model="dima806/facial_emotions_image_detection"
)

FOCUS_LABELS = {"happy", "neutral", "surprise"}
DISTRACTED_LABELS = {"sad", "fear", "disgust", "angry"}

def predict_focus(frame_rgb):
    img = Image.fromarray(frame_rgb)
    results = classifier(img)
    top_label = results[0]["label"].lower()
    if top_label in FOCUS_LABELS:
        return "FOCUSED 🟢", results[0]["score"]
    else:
        return "DISTRACTED 🔴", results[0]["score"]


cap = cv2.VideoCapture(0)
while True:
    ret, frame = cap.read()
    if not ret:
        break
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    label, conf = predict_focus(frame_rgb)
    cv2.putText(frame, f"{label} ({conf:.2f})", (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)
    cv2.imshow("Student Focus Detection", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()