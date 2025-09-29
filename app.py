from flask import Flask, render_template, request, jsonify
import numpy as np
import cv2
import base64
import joblib
import os

app = Flask(__name__)


MODELS_DIR = "C:/Users/nikhi/Desktop/egg gender prediction/output/models"

try:
    MODEL_PATH = os.path.join(MODELS_DIR, "logistic_regression.pkl")
    model = joblib.load(MODEL_PATH)
    
    scaler = None
    scaler_path = os.path.join(MODELS_DIR, "scaler.pkl")
    if os.path.exists(scaler_path):
        scaler = joblib.load(scaler_path)
    print("Models loaded successfully.")
except Exception as e:
    print(f"Error loading models: {e}")
    model = None
    scaler = None
    exit()


def remove_background(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    
    _, mask = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    if not contours:
        return None
    
    largest_contour = max(contours, key=cv2.contourArea)
    
    final_mask = np.zeros_like(gray, dtype=np.uint8)
    cv2.drawContours(final_mask, [largest_contour], -1, 255, cv2.FILLED)
    

    return cv2.bitwise_and(image, image, mask=final_mask)

def fit_ellipse_and_get_shape_index(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    
    edges = cv2.Canny(gray, 50, 150)
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    if len(contours) == 0:
        return None, None, None, None, None

    largest = max(contours, key=cv2.contourArea)
    area = cv2.contourArea(largest)
    
    if area < 1000 or len(largest) < 5:
        return None, None, None, None, None

    ellipse = cv2.fitEllipse(largest)
    long_axis = max(ellipse[1])
    short_axis = min(ellipse[1])
    shape_index = short_axis / long_axis
    
    center = (int(ellipse[0][0]), int(ellipse[0][1]))
    angle = ellipse[2]

    ellipse_dict = {
        "cx": center[0],
        "cy": center[1],
        "major": float(long_axis),
        "minor": float(short_axis),
        "angle": float(angle)
    }
    
    cv2.ellipse(image, ellipse, (255, 106, 106), 4)
    
    return long_axis, short_axis, shape_index, ellipse_dict, image


@app.route('/')
def index():
    return render_template('index.html')

@app.route('/camera')
def camera_page():
    return render_template('camera.html')

@app.route('/predict', methods=['POST'])
def predict():
    if not model:
        return jsonify({"error": "Model not loaded."}), 500

    try:
        data = request.get_json()
        img_data = data['image'].split(',')[1]
        img_bytes = base64.b64decode(img_data)
        np_arr = np.frombuffer(img_bytes, np.uint8)
        frame = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)

        h, w, _ = frame.shape
        min_dim = min(h, w)
        start_x = (w - min_dim) // 2
        start_y = (h - min_dim) // 2
        cropped = frame[start_y:start_y+min_dim, start_x:start_x+min_dim]

        bg_removed = remove_background(cropped)
        if bg_removed is None:
            return jsonify({"error": "No egg detected"}), 400

        long_axis, short_axis, shape_index, ellipse_dict, processed_image = fit_ellipse_and_get_shape_index(bg_removed)
        if long_axis is None:
            return jsonify({
                "error": "No egg detected"
            }), 400

        features = np.array([[short_axis, long_axis, shape_index]])
        if scaler:
            features = scaler.transform(features)

        prob = model.predict_proba(features)[0]
        gender = "Male" if prob[1] > prob[0] else "Female"
        
        _, buffer = cv2.imencode('.jpg', processed_image)
        processed_image_b64 = base64.b64encode(buffer).decode('utf-8')

        return jsonify({
            "gender": gender,
            "confidence": round(max(prob) * 100, 2),
            "shape_index": round(float(shape_index), 3),
            "ellipse": ellipse_dict,
            "processed_image": processed_image_b64
        })

    except Exception as e:
        print(f"Prediction Error: {e}")
        return jsonify({"error": "An internal server error occurred."}), 500


if __name__ == "__main__":
    app.run(debug=True)
