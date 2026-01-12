import cv2
import mediapipe as mp

mp_face = mp.solutions.face_detection
face_detector = mp_face.FaceDetection(model_selection=0, min_detection_confidence=0.5)

def detect_faces(frame):
    img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = face_detector.process(img_rgb)

    faces = []

    if results.detections:
        h, w, _ = frame.shape
        for det in results.detections:
            box = det.location_data.relative_bounding_box

            x = int(box.xmin * w)
            y = int(box.ymin * h)
            width = int(box.width * w)
            height = int(box.height * h)

            faces.append((x, y, width, height))

    return faces
