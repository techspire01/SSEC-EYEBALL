import sys
from PyQt5.QtWidgets import QApplication, QWidget, QLabel, QVBoxLayout
from PyQt5.QtCore import QTimer
from PyQt5.QtGui import QImage, QPixmap
import dlib
import cv2
import numpy as np
import urllib.request
import http.client  # Import the http.client module
from time import sleep
from gaze_tracking import GazeTracking

import os
print(os.path.exists("shape_predictor_68_face_landmarks.dat"))

ft = 0
gaze = GazeTracking()
webcam = cv2.VideoCapture(1)
base = "http://192.168.137.81/"

def transfer(my_url):  # Use to send and receive data
    try:
        n = urllib.request.urlopen(base + my_url).read()
        n = n.decode("utf-8")
        return n
    except http.client.HTTPException as e:
        print(f"HTTP Exception: {e}")
        return None
    except Exception as e:
        print(f"Unexpected Exception: {e}")
        return None

class BlinkApp(QWidget):
    def __init__(self):
        super().__init__()

        self.init_ui()
        self.h = 0
        self.t = 0
        self.ak = 0
        self.bk = 0
        self.ck = 0
        self.dk = 0

        # OpenCV variables
        self.cap = cv2.VideoCapture(0)  # Use the appropriate camera index (0 for the default camera)
        self.detector = dlib.get_frontal_face_detector()
        self.predictor = dlib.shape_predictor("shape_predictor_68_face_landmarks.dat")

        # Define constants for blink detection
        self.EYE_AR_THRESH = 0.23
        self.EYE_AR_CONSEC_FRAMES = 3  # Adjust the number of consecutive frames as needed

        # Initialize blink count, light status, and fan status
        self.blink_count = 0
        self.light_status = "OFF"
        self.fan_status = "OFF"
        self.consec_frame_count = 0

        # Timer for processing frames
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.process_frame)
        self.timer.start(30)  # Adjust the timer interval as needed

        # Timer to reset blink count every 10 seconds
        self.reset_timer = QTimer(self)
        self.reset_timer.timeout.connect(self.reset_blink_count)
        self.reset_timer.start(10000)  # 10 seconds

    def init_ui(self):
        self.video_label = QLabel(self)
        self.ear_label = QLabel("Eye Aspect Ratio: 0.0", self)
        self.light_label = QLabel("Light: OFF", self)
        self.fan_label = QLabel("Fan: OFF", self)

        layout = QVBoxLayout()
        layout.addWidget(self.video_label)
        layout.addWidget(self.ear_label)
        layout.addWidget(self.light_label)
        layout.addWidget(self.fan_label)

        self.setLayout(layout)

        self.setWindowTitle('Blink Detection App')
        self.setGeometry(100, 100, 640, 480)
        self.show()

    def shape_to_np(self, shape, dtype="int"):
        coords = np.zeros((68, 2), dtype=dtype)
        for i in range(0, 68):
            coords[i] = (shape.part(i).x, shape.part(i).y)
        return coords

    def eye_aspect_ratio(self, eye):
        # Compute the euclidean distances between the two sets of vertical eye landmarks
        A = np.linalg.norm(eye[1] - eye[5])
        B = np.linalg.norm(eye[2] - eye[4])

        # Compute the euclidean distance between the horizontal eye landmarks
        C = np.linalg.norm(eye[0] - eye[3])

        # Compute the eye aspect ratio
        ear = (A + B) / (2.0 * C)

        # Update the ear label
        self.ear_label.setText(f"Eye Aspect Ratio: {ear:.2f}")

        return ear

    def process_frame(self):
        # Grab the frame from the video capture
        ret, frame = self.cap.read()
        if not ret:
            return

        # Convert the frame to grayscale
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # Detect faces in the grayscale frame
        rects = self.detector(gray, 0)

        # Reset consecutive frame count if no face is detected
        if not rects:
            self.consec_frame_count = 0
            return

        # Loop over the face detections
        for rect in rects:
            # Determine the facial landmarks for the face region
            shape = self.predictor(gray, rect)
            shape = self.shape_to_np(shape)

            # Extract the left and right eye coordinates
            left_eye = shape[42:48]
            right_eye = shape[36:42]

            # Calculate eye aspect ratio for both eyes
            left_ear = self.eye_aspect_ratio(left_eye)
            right_ear = self.eye_aspect_ratio(right_eye)

            # Average eye aspect ratio
            ear = (left_ear + right_ear) / 2.0

            # Compute the convex hull for the left and right eye, then
            # visualize each of the eyes
            left_eye_hull = cv2.convexHull(left_eye)
            right_eye_hull = cv2.convexHull(right_eye)
            cv2.drawContours(frame, [left_eye_hull], -1, (0, 255, 0), 1)
            cv2.drawContours(frame, [right_eye_hull], -1, (0, 255, 0), 1)

            # Check to see if the eye aspect ratio is below the blink
            # threshold, and if so, increment the blink frame counter
            if ear < self.EYE_AR_THRESH:
                self.consec_frame_count += 1
                if self.consec_frame_count >= self.EYE_AR_CONSEC_FRAMES:
                    self.blink_count += 1
            else:
                # Reset consecutive frame count if eyes are open
                self.consec_frame_count = 0

        # Draw the total number of blinks on the frame along with
        # the computed eye aspect ratio for the frame
        cv2.putText(frame, f"Blinks: {self.blink_count}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

        # Control light and fan based on blink count
        if self.blink_count == 3 and self.h == 0:
            self.ak += 1
            if self.ak > 3:
                self.ak = 0
                self.h = 1
                self.light_status = "ON"
                ft = 1
                res = transfer(str(ft))
                print("Received data:", res)
                
        elif self.blink_count == 4 and self.h == 1:
            self.bk += 1
            if self.bk > 3:
                self.bk = 0
                self.h = 0
                self.light_status = "OFF"
                ft = 2
                res = transfer(str(ft))
                print("Received data:", res)

        if self.blink_count == 5 and self.t == 0:
            self.ck += 1
            if self.ck > 3:
                self.ck = 0
                self.t = 1
                self.fan_status = "ON"
                ft = 3
                res = transfer(str(ft))
                print("Received data:", res)
        elif self.blink_count == 6 and self.t == 1:
            self.dk += 1
            if self.dk > 3:
                self.dk = 0
                self.t = 0
                self.fan_status = "OFF"
                ft = 4
                res = transfer(str(ft))
                print("Received data:", res)

        # Update labels for light and fan status
        self.light_label.setText(f"Light: {self.light_status}")
        self.fan_label.setText(f"Fan: {self.fan_status}")

        # Display the video frame
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        img = QImage(frame, frame.shape[1], frame.shape[0], QImage.Format_RGB888)
        pixmap = QPixmap.fromImage(img)
        self.video_label.setPixmap(pixmap)

    def reset_blink_count(self):
        # Reset blink count every 10 seconds
        self.blink_count = 0

if __name__ == '__main__':
    app = QApplication(sys.argv)
    window = BlinkApp()
    sys.exit(app.exec_())
