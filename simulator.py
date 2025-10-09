import asyncio
import aiohttp
import random
import os
import time
import json
import numpy as np
from PIL import Image
import pandas as pd
import argparse
import itertools
# --- Configuration ---
# Updated port numbers as requested
YOLO11N_SERVICE_URL = "http://localhost:32371/detect"
YOLO11S_SERVICE_URL = "http://localhost:30613/detect"
YOLO11M_SERVICE_URL = "http://localhost:31243/detect"

SERVICE_URLS = [
    {"url": YOLO11N_SERVICE_URL, "model": "yolo11n"},
    {"url": YOLO11S_SERVICE_URL, "model": "yolo11s"},
    {"url": YOLO11M_SERVICE_URL, "model": "yolo11m"}
]

BASE_DIR = os.path.dirname(os.path.abspath(__file__))  # directory of the script

IMAGES_DIR = os.path.join(BASE_DIR, "images", "test")
RESULT_DIR = os.path.join(BASE_DIR, "images", "results")
IMAGE_FILES = [f for f in os.listdir(IMAGES_DIR) if f.endswith('.jpg')]
# IMAGE_FILES = ['5.jpg']

# Global list to store results
results_log = []

async def process_response(response, s_time, cid, version, filename, save_path):
    """Process aiohttp response and store timing metrics in the global log."""
    try:
        e2e_delay = time.time() - s_time
        status_code = response.status
        
        result_data = {
            'time': time.time(),
            'cid': cid,
            'model_name': version,
            'file_name': filename,
            'e2e_delay (s)': e2e_delay,
            'http_status': status_code,
            'propagation_delay (s)': None,
            'processing_delay (ms)': None,
            'cpu_percent': None,
            'cores_used': None,
            'memory_percent': None,
            'node': None,
            'status': 'failed'
        }

        if status_code == 200:
            json_response = await response.json()
            if 'detection_results' in json_response:
                server_client = json_response.get('serverclientprop', result_data['time'])
                server_side_prop = result_data['time'] - server_client
                process_time = json_response.get('proc_time', 0) * 1000
                client_side_prop = json_response.get('clientsideprop', 0)
                
                result_data.update({
                    'propagation_delay (s)': client_side_prop + server_side_prop,
                    'processing_delay (ms)': process_time,
                    'cpu_percent': json_response.get('cpu_percent'),
                    'cores_used': json_response.get('cores_used'),
                    'memory_percent': json_response.get('memory_percent'),
                    'node': json_response.get('node'),
                    'status': 'success'
                })
        else:
             result_data['status'] = f'failed_{status_code}'
        print(f"{status_code}: {version} - {filename} - E2E Delay: {e2e_delay:.3f}s, Propagation: {result_data['propagation_delay (s)']}, Processing: {result_data['processing_delay (ms)']}ms")
    except Exception as e:
        print(f"Error processing response for {filename}: {e}")
        result_data['status'] = 'error'
    
    results_log.append(result_data)


async def send_request(session, selected_service, max_retries=3):
    """Send one request with a random image to a specific service with retry logic."""
    if not IMAGE_FILES:
        print("No image files found in directory:", IMAGES_DIR)
        return

    selected_file = random.choice(IMAGE_FILES)
    img_path = os.path.join(IMAGES_DIR, selected_file)
    
    service_url = selected_service["url"]
    model_name = selected_service["model"]
    
    with open(img_path, "rb") as f:
        file_content = f.read()

    data = aiohttp.FormData()
    data.add_field('img', file_content, filename=selected_file)

    for attempt in range(max_retries):
        try:
            start_time = time.time()
            print(f"Request (Attempt {attempt + 1}/{max_retries}):", model_name, "File:", selected_file)
            
            async with session.post(service_url, headers={"clientside": str(start_time)}, data=data, timeout=aiohttp.ClientTimeout(total=100)) as response:
                if response.status == 500 and attempt < max_retries - 1:
                    print(f"Received 500 error for {selected_file}. Retrying in 1 second...")
                    await asyncio.sleep(1)
                    continue
                
                await process_response(response, start_time, "client_01", model_name, selected_file, RESULT_DIR)
                return  # Exit on successful processing or non-500 error
                    
        except aiohttp.ClientConnectorError as e:
            print(f"Connection error for {selected_file}: {e}")
            if attempt < max_retries - 1:
                print("Retrying in 1 second...")
                await asyncio.sleep(1)
            else:
                print(f"Max retries reached for {selected_file}. Request failed.")
                break
        except Exception as e:
            print(f"Unexpected error in send_request for {selected_file}: {e}")
            break  # Exit on other unexpected errors


async def main(burst_size, interval, duration_seconds):
    """Main function to coordinate all requests."""
    print(f"Starting workload: Sending bursts of {burst_size} requests every {interval} seconds for {duration_seconds} seconds.")
    
    service_cycler = itertools.cycle(SERVICE_URLS)
    start_time = time.time()
    all_tasks = []

    async with aiohttp.ClientSession() as session:
        while time.time() - start_time < duration_seconds:
            print(f"Sending burst of {burst_size} requests...")
            for _ in range(burst_size):
                selected_service = next(service_cycler)
                task = asyncio.create_task(send_request(session, selected_service))
                all_tasks.append(task)
            
            # Wait for the specified interval before sending the next burst
            await asyncio.sleep(interval)
        
        # Wait for all initiated tasks to complete before exiting
        print("Duration reached. Waiting for all outstanding requests to complete...")
        await asyncio.gather(*all_tasks, return_exceptions=True)

def save_results(output_file):
    """Saves the collected results to a CSV file."""
    if results_log:
        df = pd.DataFrame(results_log)
        output_dir = os.path.dirname(output_file)
        if output_dir:
            os.makedirs(output_dir, exist_ok=True)
        df.to_csv(output_file, index=False)
        print(f"\nResults saved to {output_file}")
    else:
        print("\nNo results were collected to save.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run a workload simulation against YOLOv11 services.")
    parser.add_argument('--burst-size', type=int, default=10, help="Number of concurrent requests per burst.")
    parser.add_argument('--interval', type=float, default=1.0, help="Time in seconds between bursts.")
    parser.add_argument('--duration', type=int, default=60, help="Duration of the test in seconds.")
    parser.add_argument('--output-file', type=str, default=f"{BASE_DIR}/experiment_results/default.csv", help="File path to save the results CSV.")

    args = parser.parse_args()

    try:
        if not IMAGE_FILES:
            print(f"Error: No images found in {IMAGES_DIR}. Aborting.")
        else:
            asyncio.run(main(args.burst_size, args.interval, args.duration))
    except KeyboardInterrupt:
        print("\nSimulation interrupted by user. Saving collected results...")
    finally:
        save_results(args.output_file)
