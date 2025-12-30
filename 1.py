import cv2
import dlib
from scipy.spatial import distance as dist

# Load pre-trained face detector and eye detector
face_detector = dlib.get_frontal_face_detector()
eye_detector = dlib.get_frontal_face_detector()

# Load pre-trained shape predictor for facial landmarks
predictor = dlib.shape_predictor("shape_predictor_68_face_landmarks.dat")

# Thresholds for determining eye position and blinking
EAR_THRESHOLD = 0.2  # Eye aspect ratio threshold for blinking
EYE_POSITION_THRESHOLD = 0.2  # Threshold for determining eye position

# Function to calculate the eye aspect ratio (EAR)
def eye_aspect_ratio(eye):
    # Compute the euclidean distances between the two sets of vertical eye landmarks
    A = dist.euclidean(eye[1], eye[5])
    B = dist.euclidean(eye[2], eye[4])

    # Compute the euclidean distance between the horizontal eye landmarks
    C = dist.euclidean(eye[0], eye[3])

    # Compute the eye aspect ratio
    ear = (A + B) / (2.0 * C)
    return ear

# Start capturing video
cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Convert frame to grayscale
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # Detect faces in the grayscale frame
    faces = face_detector(gray)

    for face in faces:
        # Get facial landmarks
        landmarks = predictor(gray, face)

        # Extract left and right eye coordinates
        left_eye = [(landmarks.part(i).x, landmarks.part(i).y) for i in range(36, 42)]
        right_eye = [(landmarks.part(i).x, landmarks.part(i).y) for i in range(42, 48)]

        # Calculate eye aspect ratio (EAR) for both eyes
        left_ear = eye_aspect_ratio(left_eye)
        right_ear = eye_aspect_ratio(right_eye)

        # Determine eye position
        if abs(left_ear - right_ear) < EYE_POSITION_THRESHOLD:
            eye_position = "Center"
        elif left_ear > right_ear:
            eye_position = "Left"
        else:
            eye_position = "Right"

        # Check for blinking
        if left_ear < EAR_THRESHOLD and right_ear < EAR_THRESHOLD:
            blinking = True
        else:
            blinking = False

        # Draw eye position and blinking status on the frame
        cv2.putText(frame, f"Eye Position: {eye_position}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.putText(frame, f"Blinking: {blinking}", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

        # Draw eyes on the frame
        for (x, y) in left_eye:
            cv2.circle(frame, (x, y), 2, (0, 255, 0), -1)
        for (x, y) in right_eye:
            cv2.circle(frame, (x, y), 2, (0, 255, 0), -1)

    # Display the frame
    cv2.imshow("Eye Tracking", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Release the video capture object and close all windows
cap.release()
cv2.destroyAllWindows()
