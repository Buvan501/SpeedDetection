# main.py
# This script serves as the main entry point for the AI Speed Detection System.
# It orchestrates all components: video processing, real-time object detection,
# tracking, speed calculation, visualization, and data logging.

import cv2
import sqlite3
from datetime import datetime
import numpy as np
import os
import torch


# --- Configuration (config.py) ---
class Config:
    """
    Configuration settings for the application.
    """
    VIDEO_SOURCE = "videos/traffic.mp4"  # Path to video file or camera index (e.g., 0)
    SPEED_LIMIT_KMH = 50  # Speed limit in kilometers per hour

    # Calibration: Real-world distance in meters that corresponds to a measured pixel distance.
    # This value MUST be calibrated for accurate speed measurement.
    PIXELS_PER_METER = 20  # Placeholder value

    # YOLO Model settings for PyTorch Hub
    YOLO_MODEL_PATH = "models/yolov7.pt"  # Path to model weights

    # Classes to detect and track from the COCO dataset
    TARGET_CLASSES = ["car", "truck", "bus", "motorbike", "bicycle"]
    PERSON_CLASS = "person"

    # Database settings
    DB_PATH = "violations.db"


# --- Database Handler (database.py) ---
class DatabaseHandler:
    """
    Handles all interactions with the SQLite database.
    """

    def __init__(self, db_path):
        """Initializes the database connection and creates the violations table if it doesn't exist."""
        try:
            self.conn = sqlite3.connect(db_path)
            self.cursor = self.conn.cursor()
            self.create_table()
        except sqlite3.Error as e:
            print(f"Database error: {e}")
            self.conn = None

    def create_table(self):
        """Creates the 'violations' table."""
        if self.conn:
            self.cursor.execute("""
                CREATE TABLE IF NOT EXISTS violations (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TEXT NOT NULL,
                    speed REAL NOT NULL,
                    license_plate TEXT,
                    vehicle_color TEXT
                )
            """)
            self.conn.commit()

    def log_violation(self, speed, license_plate, color):
        """Logs a speed violation event to the database."""
        if self.conn:
            timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            try:
                self.cursor.execute("""
                    INSERT INTO violations (timestamp, speed, license_plate, vehicle_color)
                    VALUES (?, ?, ?, ?)
                """, (timestamp, speed, license_plate, color))
                self.conn.commit()
                print(f"Logged violation: Speed={speed:.2f} km/h, Plate={license_plate}, Color={color}")
            except sqlite3.Error as e:
                print(f"Failed to log violation: {e}")

    def close(self):
        """Closes the database connection."""
        if self.conn:
            self.conn.close()


# --- AI & CV Modules (data_extractor.py, etc.) ---
def extract_color(frame, bbox):
    """
    Identifies the primary color of the vehicle within the bounding box.
    """
    x, y, w, h = bbox
    # Define a region of interest (ROI) in the center of the box to avoid edges/background
    y_start, y_end = max(0, y + h // 4), min(frame.shape[0], y + 3 * h // 4)
    x_start, x_end = max(0, x + w // 4), min(frame.shape[1], x + 3 * w // 4)

    if y_start >= y_end or x_start >= x_end:
        return "Unknown"

    roi = frame[y_start:y_end, x_start:x_end]
    # Convert ROI to HSV color space for better color segmentation
    hsv_roi = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)

    # Define color ranges in HSV
    color_ranges = {
        "Red": ([0, 70, 50], [10, 255, 255]),
        "Blue": ([100, 150, 0], [140, 255, 255]),
        "Green": ([36, 50, 70], [89, 255, 255]),
        "White": ([0, 0, 200], [180, 50, 255]),
        "Black": ([0, 0, 0], [180, 255, 50]),
        "Gray": ([0, 0, 51], [180, 50, 199])
    }

    max_pixels = 0
    detected_color = "Other"

    for color, (lower, upper) in color_ranges.items():
        lower = np.array(lower)
        upper = np.array(upper)
        mask = cv2.inRange(hsv_roi, lower, upper)
        pixel_count = cv2.countNonZero(mask)

        if pixel_count > max_pixels:
            max_pixels = pixel_count
            detected_color = color

    return detected_color


def mock_extract_license_plate(frame, bbox):
    """
    MOCK FUNCTION: Simulates license plate OCR.
    A real implementation would use a library like EasyOCR.
    """
    x, y, w, h = bbox
    return f"MOCK-{x % 1000:03d}"


# --- Main Application Logic ---
class SpeedDetectionApp:
    def __init__(self, config):
        self.config = config
        self.db_handler = DatabaseHandler(config.DB_PATH)
        self.video_capture = cv2.VideoCapture(config.VIDEO_SOURCE)
        if not self.video_capture.isOpened():
            raise IOError(f"Cannot open video source: {config.VIDEO_SOURCE}")

        self.fps = self.video_capture.get(cv2.CAP_PROP_FPS) or 30

        # Load YOLOv7 model from PyTorch Hub
        self.model = torch.hub.load('WongKinYiu/yolov7', 'custom', config.YOLO_MODEL_PATH, trust_repo=True)

        # Set device (GPU if available)
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model.to(self.device)
        print(f"Using device: {self.device}")

        # Tracking state
        self.tracked_vehicles = {}
        self.next_track_id = 0

    def detect_objects(self, frame):
        """
        Performs object detection on a frame using the YOLOv7 model.
        """
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.model(rgb_frame)

        detections_df = results.pandas().xyxy[0]
        detections = []
        for _, row in detections_df.iterrows():
            if row['confidence'] > 0.4:  # Confidence threshold
                x1, y1, x2, y2 = int(row['xmin']), int(row['ymin']), int(row['xmax']), int(row['ymax'])
                box = [x1, y1, x2 - x1, y2 - y1]
                detections.append((row['name'], row['confidence'], box))

        return detections

    def run(self):
        """Main loop to process video frames."""
        while True:
            ret, frame = self.video_capture.read()
            if not ret:
                print("End of video stream or error.")
                break

            current_time = self.video_capture.get(cv2.CAP_PROP_POS_MSEC) / 1000.0

            detections = self.detect_objects(frame)
            self.update_tracker(detections, current_time)
            self.process_and_visualize(frame, detections, current_time)

            cv2.imshow('AI Speed Detection System', frame)

            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

        self.cleanup()

    def update_tracker(self, detections, current_time):
        """Updates vehicle tracks with new detections using a centroid tracker."""
        current_vehicle_centroids = []
        for class_name, _, bbox in detections:
            if class_name in self.config.TARGET_CLASSES:
                x, y, w, h = bbox
                cx, cy = x + w // 2, y + h // 2
                current_vehicle_centroids.append(((cx, cy), bbox))

        if not self.tracked_vehicles:
            for (centroid, bbox) in current_vehicle_centroids:
                self.tracked_vehicles[self.next_track_id] = {
                    "centroid": centroid, "bbox": bbox, "last_update": current_time,
                    "speed_kmh": 0, "logged": False
                }
                self.next_track_id += 1
            return

        unmatched_detections_indices = list(range(len(current_vehicle_centroids)))

        for track_id, data in self.tracked_vehicles.items():
            prev_cx, prev_cy = data["centroid"]

            min_dist = float('inf')
            best_match_idx = -1

            for i in unmatched_detections_indices:
                (cx, cy), _ = current_vehicle_centroids[i]
                dist = np.sqrt((cx - prev_cx) ** 2 + (cy - prev_cy) ** 2)
                if dist < min_dist and dist < 100:  # Max distance threshold
                    min_dist = dist
                    best_match_idx = i

            if best_match_idx != -1:
                (cx, cy), bbox = current_vehicle_centroids[best_match_idx]
                time_delta = current_time - data["last_update"]
                if time_delta > 0:
                    real_dist_m = min_dist / self.config.PIXELS_PER_METER
                    speed_kmh = (real_dist_m / time_delta) * 3.6
                    # Apply exponential moving average for smoothing
                    data["speed_kmh"] = (data["speed_kmh"] * 0.9) + (speed_kmh * 0.1)

                data.update({"centroid": (cx, cy), "bbox": bbox, "last_update": current_time})
                unmatched_detections_indices.remove(best_match_idx)

        # Add new, unmatched detections
        for i in unmatched_detections_indices:
            (centroid, bbox) = current_vehicle_centroids[i]
            self.tracked_vehicles[self.next_track_id] = {
                "centroid": centroid, "bbox": bbox, "last_update": current_time,
                "speed_kmh": 0, "logged": False
            }
            self.next_track_id += 1

    def process_and_visualize(self, frame, detections, current_time):
        """Draws bounding boxes and logs violations."""
        # Visualize non-tracked detections like persons
        for class_name, _, bbox in detections:
            if class_name == self.config.PERSON_CLASS:
                x, y, w, h = bbox
                cv2.rectangle(frame, (x, y), (x + w, y + h), (255, 255, 0), 2)
                cv2.putText(frame, "Person", (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 2)

        # Process and visualize tracked vehicles
        for track_id, data in list(self.tracked_vehicles.items()):
            if current_time - data["last_update"] > 2.0:  # Remove stale tracks
                del self.tracked_vehicles[track_id]
                continue

            x, y, w, h = data["bbox"]
            speed = data["speed_kmh"]

            box_color = (0, 255, 0)  # Green for normal speed
            if speed > self.config.SPEED_LIMIT_KMH:
                box_color = (0, 0, 255)  # Red for speeding
                if not data["logged"] and speed > self.config.SPEED_LIMIT_KMH + 5:  # Log only if significantly over
                    color = extract_color(frame, data["bbox"])
                    plate = mock_extract_license_plate(frame, data["bbox"])
                    self.db_handler.log_violation(speed, plate, color)
                    data["logged"] = True

            cv2.rectangle(frame, (x, y), (x + w, y + h), box_color, 2)
            label = f"ID {track_id}: {speed:.1f} km/h"
            cv2.putText(frame, label, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, box_color, 2)

    def cleanup(self):
        """Releases all resources."""
        self.video_capture.release()
        cv2.destroyAllWindows()
        self.db_handler.close()
        print("Application cleaned up successfully.")


if __name__ == '__main__':
    # Ensure necessary folders exist
    if not os.path.exists("videos"): os.makedirs("videos")
    if not os.path.exists("models"): os.makedirs("models")

    # Create a dummy video file if none is found
    if not os.path.exists(Config.VIDEO_SOURCE):
        print(f"Creating a dummy video file at '{Config.VIDEO_SOURCE}'...")
        dummy_frame = np.zeros((480, 640, 3), dtype=np.uint8)
        cv2.putText(dummy_frame, "Placeholder Video", (150, 240), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(Config.VIDEO_SOURCE, fourcc, 30.0, (640, 480))
        for _ in range(300):
            out.write(dummy_frame)
        out.release()

    # Check for the model file before starting
    if not os.path.exists(Config.YOLO_MODEL_PATH):
        print("\n--- FATAL ERROR ---")
        print("YOLOv7 model file not found in the 'models' directory.")
        print(f"Please download 'yolov7.pt' from the official YOLOv7 GitHub releases")
        print("and place it in the 'models' folder.")
        exit()

    print("Starting AI Speed Detection System...")
    print(f"Speed Limit set to: {Config.SPEED_LIMIT_KMH} km/h")
    print("Press 'q' to exit the preview window.")

    try:
        app = SpeedDetectionApp(Config)
        app.run()
    except Exception as e:
        print(f"An unexpected error occurred: {e}")

 