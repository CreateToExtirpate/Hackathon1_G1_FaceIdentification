from flask import Flask, render_template, Response
import cv2
from ultralytics import YOLO
import numpy as np
from numpy import asarray
import tensorflow as tf
import matplotlib
from tensorflow.keras.models import load_model
from mtcnn.mtcnn import MTCNN
from PIL import Image


detector = MTCNN() 
model = YOLO('yolov8n.pt')
loaded_model = load_model("person_classifier_model.h5")

def extract_face_from_image(frame):
  required_size=(128, 128)
  faces = detector.detect_faces(frame)

  face_images = []

  for face in faces:
    # extract the bounding box from the requested face
    x1, y1, width, height = face['box']
    x2, y2 = x1 + width, y1 + height

    # extract the face
    face_boundary = frame[y1:y2, x1:x2]

    # resize pixels to the model size
    face_image = Image.fromarray(face_boundary)
    face_image = face_image.resize(required_size)
    face_array = asarray(face_image)
    face_images.append(face_array)

  return face_images

app = Flask(__name__)

@app.route('/')
def index():
    return render_template('index.html')

def gen_frames():  
    camera = cv2.VideoCapture(0)  # use 0 for web camera
    class_names = ['Chantal', 'Cheska', 'Jasmine', 'Khristine']
    while True:
        success, frame = camera.read()  # read the camera frame
        if not success:
            break
        else:
            # Perform object detection on the frame
            results = model(frame)

            # Detect faces
            extracted_face = extract_face_from_image(frame)

            if len(extracted_face) > 0:
                img_array = tf.keras.utils.img_to_array(cv2.resize(extracted_face[0],(128,128)))
                img_array = np.expand_dims(img_array, axis=0)

                # Predict face class
                prediction = loaded_model.predict(img_array)
                predicted_name = class_names[np.argmax(prediction[0])]
            else:
                predicted_name = "Unknown"

             # Visualize the results on the frame
            annotated_frame = results[0].plot()

            cv2.putText(
                annotated_frame, 
                predicted_name, 
                (50, 50),                   # Coordinates (x, y) on the image
                cv2.FONT_HERSHEY_SIMPLEX,   # Font type
                1.0,                        # Font scale (size)
                (0, 255, 0),                # Color in BGR (Green)
                2                           # Line thickness
            )

            ret, buffer = cv2.imencode('.jpg', annotated_frame)
            frame = buffer.tobytes()
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')  # concat frame one by one and show result

@app.route('/video_feed')
def video_feed():
    return Response(gen_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')

if __name__ == '__main__':
    app.run(debug=True) 