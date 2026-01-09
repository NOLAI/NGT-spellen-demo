import cv2
import mediapipe as mp
import numpy as np
import os
import string

# --- 1. Setup ---

DATA_PATH = 'sequences'

# 1. Generate A-Z automatically
alphabet = list(string.ascii_uppercase) # ['A', 'B', ... 'Z']
actions = np.array(alphabet + ['null'])

# 2. Auto-generate the Key Map
# Maps 'a' -> 'A', 'b' -> 'B', etc.
action_map = {char.lower(): char for char in alphabet}

# 3. Fix the "N" conflict
# We map '0' (zero) to 'null' so 'n' is free for the letter 'N'
action_map['0'] = 'null'

# Number of frames per sequence
sequence_length = 30

# Create directories for each action if they don't exist
for action in actions:
    if not os.path.exists(os.path.join(DATA_PATH, action)):
        os.makedirs(os.path.join(DATA_PATH, action))

# --- 2. MediaPipe Hand Model ---

mp_holistic = mp.solutions.holistic  # Using Holistic to be future-proof (can add pose/face)
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

def mediapipe_detection(image, model):
    """
    Processes an image with MediaPipe to find landmarks.
    
    Args:
        image: BGR image from OpenCV
        model: MediaPipe model (e.g., mp_hands.Hands)
        
    Returns:
        image: Image with landmarks (if any)
        results: Landmark data
    """
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB) # COLOR CONVERSION BGR 2 RGB
    image.flags.writeable = False                  # Image is no longer writeable
    results = model.process(image)                 # Make prediction
    image.flags.writeable = True                   # Image is now writeable 
    image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR) # COLOR CONVERSION RGB 2 BGR
    return image, results

def draw_styled_landmarks(image, results):
    """Draws hand landmarks with custom styling."""
    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            mp_drawing.draw_landmarks(
                image, hand_landmarks, mp_hands.HAND_CONNECTIONS,
                # Landmark drawing specs
                mp_drawing.DrawingSpec(color=(121, 22, 76), thickness=2, circle_radius=4),
                # Connection drawing specs
                mp_drawing.DrawingSpec(color=(250, 44, 250), thickness=2, circle_radius=2)
            )

def extract_keypoints(results):
    """
    Extracts landmark data into a flat NumPy array.
    If no hand is detected, it returns an array of zeros.
    """
    # We only care about the first hand detected
    if results.multi_hand_landmarks:
        hand = results.multi_hand_landmarks[0]
        # Create a flat list of x, y, z coordinates
        keypoints = np.array([[res.x, res.y, res.z] for res in hand.landmark]).flatten()
    else:
        # Return a zero array if no hand is found
        # 21 landmarks * 3 coordinates (x, y, z)
        keypoints = np.zeros(21 * 3) 
    return keypoints

# --- 3. Main Collection Loop ---

cap = cv2.VideoCapture(0)
# Set MediaPipe model
with mp_hands.Hands(
    model_complexity=0,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5) as hands:
    
    # This loop runs for every frame from the webcam
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            print("Failed to grab frame. Exiting.")
            break
            
        # Flip the frame for a "selfie" view
        frame = cv2.flip(frame, 1)

        # Make detections
        image, results = mediapipe_detection(frame, hands)

        # Draw landmarks
        draw_styled_landmarks(image, results)

        # --- 4. Key Press Logic ---
        
        # Show help text
        help_text = "Press a key to record: " + ", ".join(
            [f"'{key}' for {val}" for key, val in action_map.items()]
        )
        cv2.putText(image, help_text, (15, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(image, "Press '=' to quit.", (15, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
        
        key = cv2.waitKey(10) & 0xFF

        if key == ord('='):
            break

        # Check if the pressed key is one we're looking for
        if chr(key) in action_map:
            action = action_map[chr(key)]
            
            # Find the next available sequence number
            seq_dir = os.path.join(DATA_PATH, action)
            file_num = 0
            while os.path.exists(os.path.join(seq_dir, f"{file_num:03d}.npy")):
                file_num += 1

            print(f"\nStarting collection for '{action}', sequence {file_num}...")

            # --- 5. Recording Sequence ---
            
            # Show "STARTING..." message
            cv2.putText(image, "STARTING...", (120, 200),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 4, cv2.LINE_AA)
            cv2.imshow('OpenCV Feed', image)
            cv2.waitKey(500) # Pause for 0.5 seconds

            sequence_data = [] # This will hold the 30 frames

            # This loop runs 30 times
            for frame_num in range(sequence_length):
                # We must read a *new* frame for each step in the sequence
                ret, frame = cap.read()
                if not ret:
                    break
                
                frame = cv2.flip(frame, 1)
                image, results = mediapipe_detection(frame, hands)
                draw_styled_landmarks(image, results)

                # Show recording feedback
                cv2.putText(image, f"RECORDING: {action} - Seq {file_num} - Frame {frame_num+1}/{sequence_length}",
                            (15, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2, cv2.LINE_AA)
                cv2.imshow('OpenCV Feed', image)

                # Extract keypoints and add to our list
                keypoints = extract_keypoints(results)
                sequence_data.append(keypoints)
                
                # Needs a small waitKey, otherwise it's too fast!
                if cv2.waitKey(10) & 0xFF == ord('='):
                    cap.release()
                    cv2.destroyAllWindows()
                    exit() # Exit immediately
            
            # --- 6. Save the Sequence ---
            
            if len(sequence_data) == sequence_length:
                # Convert list to NumPy array
                np_sequence = np.array(sequence_data)
                
                # Save the file
                save_path = os.path.join(seq_dir, f"{file_num:03d}.npy")
                np.save(save_path, np_sequence)
                
                print(f"Successfully saved {save_path}")

                # Show "DONE!" message
                cv2.putText(image, "DONE!", (120, 200),
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 4, cv2.LINE_AA)
                cv2.imshow('OpenCV Feed', image)
                cv2.waitKey(500) # Pause for 0.5 seconds
            else:
                print("Recording was interrupted or failed.")


        # Show the frame
        cv2.imshow('OpenCV Feed', image)

    # --- 7. Cleanup ---
    cap.release()
    cv2.destroyAllWindows()