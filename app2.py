from flask import Flask, render_template, Response
import cv2
from ultralytics import YOLO
from ultralytics.utils.plotting import colors
import numpy as np
from tensorflow.keras.models import load_model
# from mtcnn import MTCNN

app = Flask(__name__)

# Load the YOLOv8 model
model = YOLO('hand_yolov8s.pt')
loaded_model = load_model("hand_classifier_model.h5")
# detector = MTCNN()
class_names=['paper', 'rock', 'scissors']

@app.route('/')
def index():
    return render_template('index.html')


def classify_hand(hand_crop):
    resized = cv2.resize(hand_crop, (128, 128))
    image_array = np.expand_dims(resized, axis=0).astype('float32') / 255.0
    prediction = loaded_model.predict(image_array, verbose=0)[0]
    predicted_class = int(np.argmax(prediction))
    confidence = float(prediction[predicted_class])
    return predicted_class, confidence


def gen_frames():
    camera = cv2.VideoCapture(0)  # use 0 for web camera
    while True:
        success, frame = camera.read()  # read the camera frame
        if not success:
            break
        else:
            # Perform object detection on the frame
            results = model(frame)

            # Visualize the results on the frame
            annotated_frame = results[0].plot(labels=False, conf=False)

            # For each detected object, try to get the hand if it is a person
            for result in results:
                boxes = result.boxes
                if boxes is None or len(boxes) == 0:
                    continue
                for box in boxes:
                    cls = int(box.cls[0])
                    if model.names[cls] != 'hand':
                        continue

                    x1, y1, x2, y2 = [int(v) for v in box.xyxy[0]]
                    hand_crop = frame[y1:y2, x1:x2]

                    if hand_crop.size == 0:
                        continue

                    try:
                        predicted_class, confidence = classify_hand(hand_crop)
                        label = f"hand: {class_names[predicted_class]} ({confidence:.2f})"
                        color = colors(cls, True)
                        cv2.putText(annotated_frame, label, (x1, y1 - 10),
                                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, color, 3)
                    except Exception:
                        continue

            ret, buffer = cv2.imencode('.jpg', annotated_frame)
            frame = buffer.tobytes()
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')  # concat frame one by one and show result

@app.route('/video_feed')
def video_feed():
    return Response(gen_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')

if __name__ == '__main__':
    app.run(debug=True)
