import cv2
import mediapipe as mp
import numpy as np
import pickle
from collections import deque

# --- 1. Settings ---
MODEL_PATH = 'sign_language_model.onnx'
LABEL_PATH = 'label_encoder.pkl'
CONFIDENCE_THRESHOLD = 0.7
SEQUENCE_LENGTH = 30
HOLD_FRAMES = 20  # How many frames to hold a letter to confirm it (~0.7 seconds)

# --- 2. Load Resources ---

try:
    with open(LABEL_PATH, 'rb') as f:
        label_encoder = pickle.load(f)
    actions = label_encoder.classes_
except FileNotFoundError:
    print("Error: label_encoder.pkl not found.")
    exit()

try:
    net = cv2.dnn.readNetFromONNX(MODEL_PATH)
except Exception as e:
    print(f"Error loading ONNX model: {e}")
    exit()

# --- 3. Input Name Logic ---
print("------------------------------------------------")
raw_name = input("ENTER NAME TO SPELL: ").strip().upper()
# Filter out characters that aren't in our model (except spaces)
# We assume 'actions' contains ['A', 'B', ... 'null']
valid_chars = set(actions)
target_name = [char for char in raw_name if char in valid_chars]
print(f"Spelling Target: {''.join(target_name)}")
print("------------------------------------------------")

# --- 4. Helper Functions ---
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

def mediapipe_detection(image, model):
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    image.flags.writeable = False
    results = model.process(image)
    image.flags.writeable = True
    image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    return image, results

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

# --- 5. Main Loop ---

sequence = deque(maxlen=SEQUENCE_LENGTH)
predictions_list = deque(maxlen=10)
current_prediction = ""
current_confidence = 0.0

# GAME STATE VARIABLES
current_letter_index = 0
frame_hold_counter = 0 # Counts how long you've held the right letter
game_completed = False

cap = cv2.VideoCapture(0) # Use 1 for Mac Webcam

with mp_hands.Hands(
    model_complexity=0,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5) as hands:
    
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
            
        frame = cv2.flip(frame, 1)
        image, results = mediapipe_detection(frame, hands)
        
        # Only draw landmarks if game isn't finished (cleaner look)
        if not game_completed:
            if results.multi_hand_landmarks:
                for hand_landmarks in results.multi_hand_landmarks:
                    mp_drawing.draw_landmarks(image, hand_landmarks, mp_hands.HAND_CONNECTIONS)

        # --- PREDICTION LOGIC ---
        keypoints = extract_keypoints(results)
        normalized_keypoints = normalize_keypoints(keypoints)
        sequence.append(normalized_keypoints)

        if len(sequence) == SEQUENCE_LENGTH:
            # ONNX Inference
            input_data = np.array(sequence, dtype=np.float32)
            input_data = np.expand_dims(input_data, axis=0)
            net.setInput(input_data)
            prediction = net.forward()
            
            predicted_index = np.argmax(prediction[0])
            confidence = prediction[0][predicted_index]
            current_confidence = confidence

            # Smoothing
            if confidence > CONFIDENCE_THRESHOLD:
                p_letter = label_encoder.inverse_transform([predicted_index])[0]
                predictions_list.append(p_letter)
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

        # --- SPELLING GAME LOGIC ---
        
        if not game_completed and len(target_name) > 0:
            target_char = target_name[current_letter_index]
            
            # Check if our smoothed prediction matches the target
            if current_prediction == target_char:
                frame_hold_counter += 1
            else:
                # If you lose the sign, reset the counter
                frame_hold_counter = 0
            
            # If held long enough, advance to next letter
            if frame_hold_counter >= HOLD_FRAMES:
                current_letter_index += 1
                frame_hold_counter = 0
                
                # Check for win condition
                if current_letter_index >= len(target_name):
                    game_completed = True

        # --- VISUALIZATION ---

        # 1. Top Banner (Debug Info)
        cv2.rectangle(image, (0, 0), (640, 40), (245, 117, 16), -1)
        cv2.putText(image, f"Detecting: {current_prediction} ({int(current_confidence*100)}%)", (15, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)

        # 2. Bottom Banner (The Game UI)
        # Draw a semi-transparent box at the bottom
        overlay = image.copy()
        cv2.rectangle(overlay, (0, 400), (640, 480), (0, 0, 0), -1)
        alpha = 0.6
        image = cv2.addWeighted(overlay, alpha, image, 1 - alpha, 0)

        if game_completed:
            # WIN SCREEN
            cv2.putText(image, f"DONE! {''.join(target_name)}", (140, 450),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 255, 0), 3, cv2.LINE_AA)
        else:
            # GAME PROGRESS
            # Construct the string: Completed parts + [Current] + Remaining
            
            # Draw completed letters (Green)
            start_x = 50
            for i, char in enumerate(target_name):
                color = (200, 200, 200) # Grey (Future)
                thickness = 2
                
                if i < current_letter_index:
                    color = (0, 255, 0) # Green (Done)
                elif i == current_letter_index:
                    color = (0, 255, 255) # Yellow (Current)
                    # Draw a "loading bar" under the current letter
                    if frame_hold_counter > 0:
                        bar_width = int((frame_hold_counter / HOLD_FRAMES) * 40)
                        cv2.rectangle(image, (start_x, 465), (start_x + bar_width, 470), (0, 255, 255), -1)
                
                cv2.putText(image, char, (start_x, 450),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.5, color, thickness, cv2.LINE_AA)
                start_x += 60 # Spacing between letters

        cv2.imshow('Spelling Game', image)
        
        # Reset game with 'r'
        key = cv2.waitKey(10) & 0xFF
        if key == ord('q'):
            break
        if key == ord('r'):
            current_letter_index = 0
            game_completed = False
            frame_hold_counter = 0

    cap.release()
    cv2.destroyAllWindows()