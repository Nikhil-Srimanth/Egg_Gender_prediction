from flask import Flask, render_template, request, redirect, url_for
import tensorflow as tf
import numpy as np
import cv2
import os
from werkzeug.utils import secure_filename


app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'uploads'
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

MODEL_PATH = "C:/Users/nikhi/Desktop/egg gender prediction/models15/egg_gender_model_11.h5"
model = tf.keras.models.load_model(MODEL_PATH)

IMG_HEIGHT = 224
IMG_WIDTH = 224

def remove_background(image):
    mask = np.zeros(image.shape[:2], np.uint8)
    bgd_model = np.zeros((1, 65), np.float64)
    fgd_model = np.zeros((1, 65), np.float64)
    rect = (10, 10, image.shape[1]-10, image.shape[0]-10)
    cv2.grabCut(image, mask, rect, bgd_model, fgd_model, 5, cv2.GC_INIT_WITH_RECT)
    mask2 = np.where((mask==2)|(mask==0),0,1).astype('uint8')
    return image*mask2[:, :, np.newaxis]

def fit_ellipse(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5,5), 0)
    _, thresh = cv2.threshold(blur, 50, 255, cv2.THRESH_BINARY)
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if len(contours) > 0:
        largest = max(contours, key=cv2.contourArea)
        if len(largest) >= 5:
            ellipse = cv2.fitEllipse(largest)
            long_axis = max(ellipse[1])
            short_axis = min(ellipse[1])
            shape_index = short_axis / long_axis
            cv2.ellipse(image, ellipse, (0,255,0), 2)
            return image, long_axis, short_axis, shape_index
    return image, None, None, None

def preprocess_image(image_path):
    img = cv2.imread(image_path)
    h, w, _ = img.shape
    min_dim = min(h, w)
    start_x = (w - min_dim) // 2
    start_y = (h - min_dim) // 2
    cropped = img[start_y:start_y+min_dim, start_x:start_x+min_dim]
    back_removed = remove_background(cropped)
    img_ellipse, long_axis, short_axis, shape_index = fit_ellipse(back_removed)

    # Prepare for CNN prediction
    rgb_image = cv2.cvtColor(cropped, cv2.COLOR_BGR2RGB)
    resized = cv2.resize(rgb_image, (IMG_HEIGHT, IMG_WIDTH))
    normalized = resized.astype('float32') / 255.0
    input_img = np.expand_dims(normalized, axis=0)

    # CNN prediction
    predictions = model.predict(input_img)
    class_idx = np.argmax(predictions[0])
    confidence = float(predictions[0][class_idx])
    gender = "Male" if class_idx == 0 else "Female"

    return gender, confidence*100, img_ellipse, long_axis, short_axis, shape_index

# Flask routes
@app.route("/", methods=["GET", "POST"])
def index():
    result = None
    if request.method == "POST":
        if 'image' not in request.files:
            return redirect(request.url)
        file = request.files['image']
        if file.filename == '':
            return redirect(request.url)
        if file:
            filename = secure_filename(file.filename)
            filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            file.save(filepath)
            gender, confidence, img_ellipse, long_axis, short_axis, shape_index = preprocess_image(filepath)
            result = {
                "gender": gender,
                "confidence": f"{confidence:.2f}%",
                "long_axis": long_axis,
                "short_axis": short_axis,
                "shape_index": shape_index
            }
            # Optionally save image with ellipse overlay
            cv2.imwrite(os.path.join(app.config['UPLOAD_FOLDER'], f"processed_{filename}"), img_ellipse)
    return render_template("index.html", result=result)

if __name__ == "__main__":
    app.run(debug=True)
