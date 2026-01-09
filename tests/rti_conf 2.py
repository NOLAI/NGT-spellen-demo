import cv2
import mediapipe as mp
import numpy as np
import pickle
from collections import deque

# --- 1. Settings ---
MODEL_PATH = 'train/sign_language_model.onnx'
LABEL_PATH = 'train/label_encoder.pkl'
CONFIDENCE_THRESHOLD = 0.7
SEQUENCE_LENGTH = 30

# --- 2. Load Resources ---

# Load Label Encoder
try:
    with open(LABEL_PATH, 'rb') as f:
        label_encoder = pickle.load(f)
    actions = label_encoder.classes_
    print(f"Loaded actions: {actions}")
except FileNotFoundError:
    print("Error: label_encoder.pkl not found.")
    exit()

# Load ONNX Model using OpenCV
try:
    net = cv2.dnn.readNetFromONNX(MODEL_PATH)
    print("ONNX Model loaded successfully.")
except Exception as e:
    print(f"Error loading ONNX model: {e}")
    exit()

# --- 3. Helper Functions ---

mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

def mediapipe_detection(image, model):
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    image.flags.writeable = False
    results = model.process(image)
    image.flags.writeable = True
    image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    return image, results

def draw_styled_landmarks(image, results):
    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            mp_drawing.draw_landmarks(
                image, hand_landmarks, mp_hands.HAND_CONNECTIONS,
                mp_drawing.DrawingSpec(color=(121, 22, 76), thickness=2, circle_radius=4),
                mp_drawing.DrawingSpec(color=(250, 44, 250), thickness=2, circle_radius=2)
            )

def extract_keypoints(results):
    if results.multi_hand_landmarks:
        hand = results.multi_hand_landmarks[0]
        keypoints = np.array([[res.x, res.y, res.z] for res in hand.landmark]).flatten()
    else:
        keypoints = np.zeros(21 * 3)
    return keypoints

def normalize_keypoints(keypoints_63):
    if np.all(keypoints_63 == 0):
        return keypoints_63
    keypoints_21_3 = keypoints_63.reshape(21, 3)
    wrist = keypoints_21_3[0:1, :]
    normalized = keypoints_21_3 - wrist
    max_val = np.max(np.abs(normalized))
    if max_val == 0: max_val = 1
    normalized = normalized / max_val
    return normalized.flatten()

# --- 4. Main Loop ---

sequence = deque(maxlen=SEQUENCE_LENGTH)
predictions_list = deque(maxlen=10)
current_prediction = ""
current_confidence = 0.0 
current_raw_letter = "" # Store the raw letter for display

# NOTE: Using Index 1 (Safest for Mac M1 external/webcam)
cap = cv2.VideoCapture(0)

with mp_hands.Hands(
    model_complexity=0,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5) as hands:
    
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            print("Camera not found.")
            break
            
        frame = cv2.flip(frame, 1)
        image, results = mediapipe_detection(frame, hands)
        draw_styled_landmarks(image, results)

        # Prediction Logic
        keypoints = extract_keypoints(results)
        normalized_keypoints = normalize_keypoints(keypoints)
        sequence.append(normalized_keypoints)

        if len(sequence) == SEQUENCE_LENGTH:
            # Prepare input for ONNX (OpenCV DNN)
            input_data = np.array(sequence, dtype=np.float32)
            input_data = np.expand_dims(input_data, axis=0)
            
            # Set Input
            net.setInput(input_data)
            
            # Run Inference
            prediction = net.forward()
            
            # prediction[0] contains probabilities for [A, B, C, J, Z, null]
            # 
            # The model outputs a list of probabilities (e.g., A:0.1, B:0.8, C:0.1). 
            # We take the highest one.
            
            predicted_index = np.argmax(prediction[0])
            confidence = prediction[0][predicted_index]
            
            # Get the raw letter RIGHT NOW (before smoothing)
            current_raw_letter = label_encoder.inverse_transform([predicted_index])[0]
            current_confidence = confidence

            # Smoothing Logic (Requires 7/10 frames to agree)
            if confidence > CONFIDENCE_THRESHOLD:
                predictions_list.append(current_raw_letter)
            else:
                if 'null' in actions: predictions_list.append('null')
                else: predictions_list.append('')

            if len(predictions_list) == 10:
                most_common = max(set(predictions_list), key=predictions_list.count)
                if predictions_list.count(most_common) >= 7:
                    if most_common != 'null':
                        current_prediction = most_common
                    else:
                        current_prediction = "" 

        # --- DISPLAY VISUALIZATION ---
        
        # 1. Top Banner (Bigger to fit more info)
        cv2.rectangle(image, (0, 0), (640, 60), (245, 117, 16), -1)
        
        # 2. Main Prediction Text (Stable)
        cv2.putText(image, f"Prediction: {current_prediction}", (15, 35),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2, cv2.LINE_AA)

        # 3. Live Stats (Raw Confidence) - Displays what the model sees *right now*
        # This helps you see if it's flickering between M and N
        stats_text = f"Live: {current_raw_letter} ({current_confidence * 100:.1f}%)"
        cv2.putText(image, stats_text, (15, 55),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (230, 230, 230), 1, cv2.LINE_AA)

        # 4. Confidence Bar (Left Side)
        if len(sequence) == SEQUENCE_LENGTH:
            # Height of bar based on confidence (0 to 1)
            bar_height = int(current_confidence * 200) 
            
            # Color Logic: Red (<50%), Yellow (50-70%), Green (>70%)
            if current_confidence > 0.7:
                color = (0, 255, 0) # Green
            elif current_confidence > 0.5:
                color = (0, 255, 255) # Yellow
            else:
                color = (0, 0, 255) # Red
            
            # Draw background bar
            cv2.rectangle(image, (600, 100), (630, 300), (200, 200, 200), 1)
            # Draw fill
            cv2.rectangle(image, (600, 300 - bar_height), (630, 300), color, -1)
            cv2.putText(image, f"{int(current_confidence*100)}%", (590, 320), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

        cv2.imshow('OpenCV Feed', image)
        if cv2.waitKey(10) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()