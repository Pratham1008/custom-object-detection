import os
from flask import Flask, render_template, request, url_for, send_from_directory, jsonify
from ultralytics import YOLO
from werkzeug.utils import secure_filename
import cv2

app = Flask(__name__)

# --- Configuration ---
UPLOAD_FOLDER = 'static/uploads'
RESULT_FOLDER = 'static/results'
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg'}

app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['RESULT_FOLDER'] = RESULT_FOLDER
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024

# --- Load BOTH Models ---
try:
    # Your custom-trained specialist model
    model_custom = YOLO('best.pt')
    print("Custom model ('best.pt') loaded successfully.")
    
    # The general-purpose model
    model_general = YOLO('yolov8n.pt')
    print("General model ('yolov8n.pt') loaded successfully.")
except Exception as e:
    print(f"Error loading models: {e}")
    model_custom = None
    model_general = None

def allowed_file(filename):
    return '.' in filename and \
           filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

# --- Main Page Route ---
@app.route('/', methods=['GET'])
def index():
    return render_template('index.html')

# --- API Route for Processing ---
@app.route('/process', methods=['POST'])
def process_image():
    if 'file' not in request.files:
        return jsonify({'error': 'No file part'}), 400
    
    file = request.files['file']
    # Get the model type from the form
    model_type = request.form.get('model_type', 'custom') # Default to 'custom'
    
    if file.filename == '':
        return jsonify({'error': 'No selected file'}), 400
        
    if file and allowed_file(file.filename):
        filename = secure_filename(file.filename)
        upload_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(upload_path)
        
        # --- Process the image ---
        
        # 1. Choose which model to use
        active_model = None
        if model_type == 'general' and model_general:
            active_model = model_general
            print("Using GENERAL model for detection.")
        elif model_custom:
            active_model = model_custom
            print("Using CUSTOM model for detection.")
        else:
            return jsonify({'error': 'Models not loaded'}), 500

        # 2. Read the image
        img = cv2.imread(upload_path)
        
        # 3. Run detection
        results = active_model(img)
        
        # 4. Draw boxes
        BOX_COLOR = (0, 255, 0) # Bright Green
        TEXT_COLOR = (0, 255, 0)
        
        for result in results:
            for box in result.boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                conf = round(float(box.conf[0]), 2)
                # Use the active model's names
                cls_name = active_model.names[int(box.cls[0])] 
                
                cv2.rectangle(img, (x1, y1), (x2, y2), BOX_COLOR, 2)
                label = f"{cls_name}: {conf}"
                cv2.putText(img, label, (x1, y1 - 10), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.9, TEXT_COLOR, 2)
        
        # 5. Save the result image
        result_filename = 'result_' + filename
        result_path = os.path.join(app.config['RESULT_FOLDER'], result_filename)
        cv2.imwrite(result_path, img) 
        
        # 6. Return JSON response
        return jsonify({
            'original_path': url_for('send_upload', filename=filename),
            'result_path': url_for('send_result', filename=result_filename)
        })
            
    return jsonify({'error': 'File type not allowed'}), 400

# --- Routes to serve the static images ---
@app.route('/uploads/<filename>')
def send_upload(filename):
    return send_from_directory(app.config['UPLOAD_FOLDER'], filename)

@app.route('/results/<filename>')
def send_result(filename):
    return send_from_directory(app.config['RESULT_FOLDER'], filename)

if __name__ == '__main__':
    os.makedirs(UPLOAD_FOLDER, exist_ok=True)
    os.makedirs(RESULT_FOLDER, exist_ok=True)
    app.run(debug=True)