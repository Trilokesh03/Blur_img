import cv2
import mediapipe as mp
import threading
import time

class WebcamStream:
    def __init__(self, src=1):
        self.stream = cv2.VideoCapture(src)
        self.ret, self.frame = self.stream.read()
        self.stopped = False

    def start(self):
        # Start the background thread. 'daemon=True' ensures it closes when you close the app.
        threading.Thread(target=self.update, args=(), daemon=True).start() # starts fn update in a new thread
        return self

    def update(self):
        # This loop runs constantly in the background
        while not self.stopped:
            self.ret, self.frame = self.stream.read()

    def read(self):
        # Main loop uses this to grab the newest frame instantly
        return self.frame

    def stop(self):
        self.stopped = True
        self.stream.release()


# Initialize MediaPipe AI
mp_face_detection = mp.solutions.face_detection
face_detector = mp_face_detection.FaceDetection(min_detection_confidence=0.5)

# Boot up the Multi-Threaded Webcam Stream
print("Booting up camera thread...")
cap = WebcamStream(1).start()

# Give the camera a brief second to warm up and grab the first few frames
time.sleep(1.0) 

while True:
    # 1. Instantly grab the newest frame from the background thread's bucket
    frame = cap.read()
    if frame is None:
        continue

    # 2. Mirror flip
    frame = cv2.flip(frame, 1)

    # 3. Create the clear backup
    clear_frame = frame.copy()

    # 4. Prepare for AI
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    
    # 5. AI Detection
    results = face_detector.process(rgb_frame)

    if results.detections:
        for detection in results.detections:
            
            # 1. Get raw matrix coordinates
            h, w, _ = frame.shape
            bboxC = detection.location_data.relative_bounding_box
            
            start_x = int(bboxC.xmin * w)
            start_y = int(bboxC.ymin * h)
            end_x = start_x + int(bboxC.width * w)
            end_y = start_y + int(bboxC.height * h)

            # 2. THE FIX: Clamp all boundaries strictly to the frame edges
            start_x = max(0, start_x)
            start_y = max(0, start_y)
            end_x = min(w, end_x)
            end_y = min(h, end_y)

            # 3. Recalculate the actual width and height in case they got chopped
            actual_w = end_x - start_x
            actual_h = end_y - start_y
            
            # 4. Extract matrix using the safe coordinates
            if actual_w > 0 and actual_h > 0:
                face_matrix = frame[start_y:end_y, start_x:end_x]
                
                
                scaling_factor = 12 
                block_size = max(1, actual_w // scaling_factor)
                

                small_w = max(1, actual_w // block_size)
                small_h = max(1, actual_h // block_size)
                
                # Shrink and enlarge using the actual, safe dimensions
                tiny_face = cv2.resize(face_matrix, (small_h, small_w), interpolation=cv2.INTER_LINEAR)
                pixelated_face = cv2.resize(tiny_face, (actual_w, actual_h), interpolation=cv2.INTER_NEAREST)
                
                # Overwrite
                frame[start_y:end_y, start_x:end_x] = pixelated_face

    # 6. Display the dual monitors
    cv2.imshow("Original Clear Feed", clear_frame)
    cv2.imshow("Privacy Enforcer", frame)

    if cv2.waitKey(1) & 0xFF == ord('x'):
        break

# Clean up the thread and close windows
cap.stop()
cv2.destroyAllWindows()