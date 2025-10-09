from flask import Flask, request, jsonify
import time
from ultralytics import YOLO
from PIL import Image
import numpy as np
import os
import psutil

app = Flask(__name__)

# Prime psutil.cpu_percent()
psutil.cpu_percent()

# model = YOLO("/app/models/yolov8n.pt")
model_type = os.getenv('MODEL_TYPE', 'yolo11n')
model = YOLO(f"/app/models/{model_type}.pt")
model.to("cpu")
NODE_NAME = os.getenv('NODE_NAME', 'unknown')

@app.route('/detect', methods=['POST'])
def detect():
    # Retrieve client-side timestamp
    client_server = float(request.headers.get('clientside')) if 'clientside' in request.headers else 'Sender time not found'
    start_time = time.time()
    # calculating client to server propagation time
    client_side_prop = start_time - client_server 

    #Check if the file part is present in the request
    if 'img' not in request.files:
        return 'File not received!', 400

    image = request.files['img']
    if image.filename == '':
        return 'File name not detected!', 400
    
    try:
        # Open the image
        im_pil = Image.open(image)

        
        # Run the YOLO model on the image
        results = model(im_pil)
        
        # Render the results and convert them to a format suitable for JSON
        annotated_img_np = np.array(results[0].plot())

        end_time = time.time()

        # Get CPU and memory usage
        cpu_percent = psutil.cpu_percent(interval=None)  # Non-blocking
        num_cpus = psutil.cpu_count()
        cores_used = (cpu_percent / 100.0) * num_cpus
        memory_percent = psutil.virtual_memory().percent
        print(f'Client prop: {client_side_prop} CPU%: {cpu_percent} Cores used: {cores_used} Mem%: {memory_percent}')


        response = {
            'detection_results': annotated_img_np.tolist(),
            'clientsideprop': client_side_prop,
            'proc_time': end_time - start_time,
            'serverclientprop': end_time,
            'cpu_percent': cpu_percent,
            'cores_used': cores_used,
            'memory_percent': memory_percent,
            'node': NODE_NAME
        }

        return jsonify(response), 200
    
    except Exception as e:
        print(f"Error during detection: {e}")
        return f'Error processing the image: {e}', 500
    
if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=True)
