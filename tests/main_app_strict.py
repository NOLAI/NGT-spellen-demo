import sys
import cv2
import numpy as np
import mediapipe as mp
import pickle
from collections import deque
from PyQt6.QtWidgets import (QApplication, QMainWindow, QWidget, QLabel, 
                             QVBoxLayout, QHBoxLayout, QLineEdit, QPushButton, 
                             QProgressBar, QFrame, QDialog)
from PyQt6.QtGui import QImage, QPixmap, QFont
from PyQt6.QtCore import pyqtSignal, pyqtSlot, Qt, QThread

# --- CONSTANTS ---
MODEL_PATH = 'train/sign_language_model.onnx'
LABEL_PATH = 'train/label_encoder 2.pkl'
REF_IMAGE_PATH = 'images/ngt_two.png' 
LOGO_PATH = 'images/Logo_NOLAI_signature_NL.png'
CONFIDENCE_THRESHOLD = 0.7
SEQUENCE_LENGTH = 304
HOLD_FRAMES = 20  # ~0.7 seconds to confirm


# --- WORKER THREAD ---
class VideoThread(QThread):
    # Signals to send data back to the GUI
    change_pixmap_signal = pyqtSignal(np.ndarray) # The video frame
    update_prediction_signal = pyqtSignal(str, float) # Current letter & confidence
    update_game_signal = pyqtSignal(int, int) # Current index, Hold progress

    def __init__(self):
        super().__init__()
        self._run_flag = True
        self.target_word = "" # The word we are trying to spell
        self.is_playing = False
        
        # Game State
        self.sequence = deque(maxlen=SEQUENCE_LENGTH)
        self.predictions_list = deque(maxlen=10)
        self.current_letter_index = 0
        self.frame_hold_counter = 0

    def set_target_word(self, word):
        self.target_word = word.upper().strip()
        self.current_letter_index = 0
        self.frame_hold_counter = 0
        self.is_playing = True

    def run(self):
        # 1. Load Model & Resources
        try:
            with open(LABEL_PATH, 'rb') as f:
                label_encoder = pickle.load(f)
            actions = label_encoder.classes_
            net = cv2.dnn.readNetFromONNX(MODEL_PATH)
        except Exception as e:
            print(f"CRITICAL ERROR: {e}")
            return

        # 2. Setup MediaPipe
        mp_hands = mp.solutions.hands
        mp_drawing = mp.solutions.drawing_utils
        
        # Use Index 0 for Mac Webcam
        cap = cv2.VideoCapture(0)

        with mp_hands.Hands(model_complexity=0, min_detection_confidence=0.5, min_tracking_confidence=0.5) as hands:
            while self._run_flag:
                ret, frame = cap.read()
                if not ret:
                    break

                # Process Frame
                frame = cv2.flip(frame, 1)
                
                # MediaPipe Detection
                image_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                image_rgb.flags.writeable = False
                results = hands.process(image_rgb)
                
                # Draw Landmarks (Baked onto the video feed)
                if results.multi_hand_landmarks:
                    for hand_landmarks in results.multi_hand_landmarks:
                        mp_drawing.draw_landmarks(
                            frame, hand_landmarks, mp_hands.HAND_CONNECTIONS,
                            mp_drawing.DrawingSpec(color=(121, 22, 76), thickness=2, circle_radius=4),
                            mp_drawing.DrawingSpec(color=(250, 44, 250), thickness=2, circle_radius=2)
                        )
                
                # --- PREDICTION LOGIC ---
                keypoints = self.extract_keypoints(results)
                normalized = self.normalize_keypoints(keypoints)
                self.sequence.append(normalized)

                current_pred = ""
                confidence = 0.0

                if len(self.sequence) == SEQUENCE_LENGTH:
                    input_data = np.array(self.sequence, dtype=np.float32)
                    input_data = np.expand_dims(input_data, axis=0)
                    net.setInput(input_data)
                    prediction = net.forward()

                    idx = np.argmax(prediction[0])
                    confidence = prediction[0][idx]
                    
                    # Smoothing
                    if confidence > CONFIDENCE_THRESHOLD:
                        p_letter = label_encoder.inverse_transform([idx])[0]
                        self.predictions_list.append(p_letter)
                    else:
                        if 'null' in actions: self.predictions_list.append('null')
                        else: self.predictions_list.append('')

                    if len(self.predictions_list) == 10:
                        most_common = max(set(self.predictions_list), key=self.predictions_list.count)
                        if self.predictions_list.count(most_common) >= 7:
                            if most_common != 'null':
                                current_pred = most_common

                # Emit Prediction Data
                self.update_prediction_signal.emit(current_pred, confidence)

                # --- SPELLING LOGIC ---
                if self.is_playing and self.target_word:
                    # Check if game is done
                    if self.current_letter_index < len(self.target_word):
                        target_char = self.target_word[self.current_letter_index]
                        
                        # Note: We filter out spaces automatically
                        if target_char == ' ':
                            self.current_letter_index += 1
                        
                        elif current_pred == target_char:
                            self.frame_hold_counter += 1
                        else:
                            self.frame_hold_counter = 0 # Reset if you lose the sign
                        
                        # Confirm Letter
                        if self.frame_hold_counter >= HOLD_FRAMES:
                            self.current_letter_index += 1
                            self.frame_hold_counter = 0
                    
                    # Emit Game State (Which letter are we on? How filled is the bar?)
                    self.update_game_signal.emit(self.current_letter_index, self.frame_hold_counter)

                # Send Image to GUI
                self.change_pixmap_signal.emit(frame)
        
        cap.release()

    def stop(self):
        self._run_flag = False
        self.wait()

    # --- Helper Methods (Copied from your previous scripts) ---
    def extract_keypoints(self, results):
        if results.multi_hand_landmarks:
            hand = results.multi_hand_landmarks[0]
            return np.array([[res.x, res.y, res.z] for res in hand.landmark]).flatten()
        return np.zeros(21 * 3)

    def normalize_keypoints(self, keypoints):
        if np.all(keypoints == 0): return keypoints
        kp = keypoints.reshape(21, 3)
        wrist = kp[0:1, :]
        kp = kp - wrist
        max_val = np.max(np.abs(kp))
        if max_val == 0: max_val = 1
        return (kp / max_val).flatten()

# --- NEW: INSTRUCTIONS POP-UP WINDOW ---
class InstructionsDialog(QDialog):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Instructies")
        self.setFixedSize(500, 500)
        self.setStyleSheet("background-color: #ffffff; color: #333;")

        layout = QVBoxLayout()
        layout.setContentsMargins(30, 30, 30, 30)
        layout.setSpacing(20)

        # Title
        title = QLabel("Hoe werkt het?")
        title.setFont(QFont("Arial", 18, QFont.Weight.Bold))
        title.setStyleSheet("color: #009B90;") 
        layout.addWidget(title)

        # Instructions Text (HTML allows for nice formatting)
        instructions = QLabel()
        instructions.setText("""
        <div style="font-family: Arial; font-size: 14px; line-height: 150%;">
            <p><b>Stap 1:</b> Typ een woord of naam in het invoerveld.</p>
            <p><b>Stap 2:</b> Klik op de <b>START</b> knop.</p>
            <p><b>Stap 3:</b> Kijk naar de letter die <span style="color:orange;"><b>oranje</b></span> is.</p>
            <p><b>Stap 4:</b> Maak het gebaar in de camera. Kijk naar het spiekbriefje rechts als je hulp nodig hebt.</p>
            <p><b>Stap 5:</b> Houd je hand stil tot de groene balk vol is.</p>
            <p><b>Stap 6:</b> Type een nieuw woord om opnieuw te spellen!</p>
            <p><b>Extra info: </b> De letter R moet naar boven gespeld worden, de letter T naar rechts en de letters met bewegingen moeten een aantal keer herhaald worden om de groene balk te vullen</p>
        </div>
        """)
        instructions.setWordWrap(True)
        layout.addWidget(instructions)
        
        layout.addStretch()

        # Close Button
        close_btn = QPushButton("Begrepen")
        close_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        close_btn.setStyleSheet("""
            QPushButton { 
                background-color: #009B90; 
                color: white; 
                padding: 12px; 
                border-radius: 8px; 
                font-weight: bold;
                font-size: 14px;
            }
            QPushButton:hover { background-color: #007A70; }
        """)
        close_btn.clicked.connect(self.accept) # Closes the window
        layout.addWidget(close_btn)

        self.setLayout(layout)

# --- FRONTEND ---
class SignLanguageApp(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("NOLAI Gebarentaal Letter Speller")
        self.setStyleSheet("background-color: #ffffff; color: #000000;")

        # Layouts
        main_widget = QWidget()
        self.setCentralWidget(main_widget)
        main_layout = QHBoxLayout() # Horizontal: Video Left, Controls Right
        main_layout.setContentsMargins(20, 20, 20, 20)
        
        # --- LEFT COLUMN ---
        # 1. Video (Top left)
        video_container = QWidget()
        video_layout = QVBoxLayout()
        
        self.image_label = QLabel("Camera Feed Laden...")
        self.image_label.setFixedSize(640, 360)
        self.image_label.setStyleSheet("""
            QLabel {
                border: 4px solid #bfbfbf; 
                border-radius: 20px; 
                background-color: #bfbfbf;
                padding: 4px; /* Keeps image inside the rounded border */
            }
        """)

        # 2. Instructions button
        self.instr_btn = QPushButton("Instructies") 
        self.instr_btn.setFixedSize(150, 50)
        self.instr_btn.setFont(QFont("Arial", 16, QFont.Weight.Bold))
        self.instr_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.instr_btn.setStyleSheet("""
            QPushButton {
                background-color: #009B90; 
                border: solid #009B90; 
                padding: 15px;
                border-radius: 8px;
                color: white;
            }
            QPushButton:hover {
                background-color: #007A70;
            }
        """)

        self.instr_btn.clicked.connect(self.open_instructions)

        # 3. Logo 
        self.logo_label = QLabel("Logo")
        self.logo_label.setFixedSize(150, 80) 
        self.logo_label.setScaledContents(True)
        # Load Logo
        logo_pixmap = QPixmap(LOGO_PATH)
        if not logo_pixmap.isNull():
            self.logo_label.setPixmap(logo_pixmap)
        else:
             # Fallback if no logo file found
            self.logo_label.setText("NOLAI")
            self.logo_label.setStyleSheet("font-weight: bold; font-size: 20px; color: #007bff; border: 1px dashed grey;")
        
        # --- LAYOUT LOGIC FOR LEFT SIDE ---
        video_layout.addWidget(self.image_label)       # Top: Video
        video_layout.addStretch()                      # Spacer
        video_layout.addWidget(self.instr_btn, alignment=Qt.AlignmentFlag.AlignLeft) # Middle: Button
        video_layout.addStretch()                      # Spacer         
        video_layout.addWidget(self.logo_label)        # Bottom: Logo
        
        video_container.setLayout(video_layout)

        
    # ----------------------

        # --- RIGHT COLUMN (Controls & Game) ---
        controls_container = QWidget()
        controls_container.setFixedWidth(500)
        controls_layout = QVBoxLayout()
        controls_layout.setAlignment(Qt.AlignmentFlag.AlignTop)

        # 1. Reference Image
        self.ref_label = QLabel("Reference Image")
        self.ref_label.setFixedSize(480, 320)
        self.ref_label.setScaledContents(True)
        self.ref_label.setStyleSheet("""
            QLabel {
                border: 4px solid #bfbfbf; 
                border-radius: 20px;
                background-color: #f0f0f0; 
                padding: 4px;
            }
        """)

        # Load image 
        pixmap = QPixmap(REF_IMAGE_PATH)
        if not pixmap.isNull():
            self.ref_label.setPixmap(pixmap)
        else:
            self.ref_label.setText("Image not found.\nPlace 'ngt_alfabet_gc.png'\nin folder.")
            self.ref_label.setStyleSheet("background-color: #444; padding: 10px;")


        # 2. Detected Label 
        self.detected_frame = QFrame()
        self.detected_frame.setStyleSheet("""
            QFrame { background-color: #f0f0f0; border-radius: 8px; border: 1px solid #ddd; }
        """)
        det_layout = QVBoxLayout()

        # 3. Game Status 
        self.game_status_label = QLabel("Ready")
        self.game_status_label.setFont(QFont("Courier New", 24, QFont.Weight.Bold))
        self.game_status_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.game_status_label.setWordWrap(True)
        self.game_status_label.setStyleSheet("color: #00ff00; margin-top: 20px;")

        # 4. Progress Bar 
        self.hold_bar = QProgressBar()
        self.hold_bar.setMaximum(HOLD_FRAMES)
        self.hold_bar.setTextVisible(False)
        self.hold_bar.setStyleSheet("""
            QProgressBar { border: 2px solid grey; border-radius: 5px; text-align: center; }
            QProgressBar::chunk { background-color: #00ff00; width: 20px; }
        """)
        self.hold_bar.hide()

        # 5. Input Field
        self.input_field = QLineEdit()
        self.input_field.setPlaceholderText("Type hier je naam...")
        self.input_field.setFont(QFont("Arial", 14))
        self.input_field.setStyleSheet("padding: 10px; border-radius: 5px; color: black; background: #ddd;")

        # 6. Start Button
        self.start_btn = QPushButton("START")
        self.start_btn.setFont(QFont("Arial", 16, QFont.Weight.Bold))
        self.start_btn.setStyleSheet("""
            QPushButton { background-color: #009B90; color: white; padding: 15px; border-radius: 8px; }
            QPushButton:hover { background-color: #007A70; }
        """)
        self.start_btn.clicked.connect(self.start_game)
        
        self.pred_label = QLabel("Detected: ...")
        self.pred_label.setFont(QFont("Arial", 16))
        self.pred_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.pred_label.setStyleSheet("border: none; color: #333;")
        
        det_layout.addWidget(self.pred_label)
        self.detected_frame.setLayout(det_layout)

        # Add widgets to Right Layout
        controls_layout.addWidget(self.ref_label) #ref image
        controls_layout.addSpacing(15)
        controls_layout.addWidget(self.detected_frame) #detect box
        controls_layout.addWidget(self.game_status_label) #game status
        controls_layout.addWidget(self.hold_bar) #progress bar (not showing when starting up application)
        controls_layout.addSpacing(20) 
        controls_layout.addStretch()
        controls_layout.addWidget(self.input_field) #input
        controls_layout.addWidget(self.start_btn) #start button
        controls_layout.addSpacing(10)
        controls_layout.addStretch()

        controls_container.setLayout(controls_layout)

        # Add columns to main layout
        main_layout.addWidget(video_container)
        main_layout.addWidget(controls_container)
        main_widget.setLayout(main_layout)

        # --- START THREAD ---
        self.thread = VideoThread()
        self.thread.change_pixmap_signal.connect(self.update_image)
        self.thread.update_prediction_signal.connect(self.update_prediction_text)
        self.thread.update_game_signal.connect(self.update_game_state)
        self.thread.start()

    def closeEvent(self, event):
        self.thread.stop()
        event.accept()

    def start_game(self):
        text = self.input_field.text()
        if text:
            self.thread.set_target_word(text)
            self.input_field.clear()
            self.input_field.setPlaceholderText(f"Spelling: {text.upper()}")
            self.hold_bar.show() #shows when application started

    def open_instructions(self):
        # Creates and shows the new dialog window
        dialog = InstructionsDialog(self)
        dialog.exec()

    @pyqtSlot(np.ndarray)
    def update_image(self, cv_img):
        """Updates the image_label with a new opencv image"""
        rgb_image = cv2.cvtColor(cv_img, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb_image.shape
        bytes_per_line = ch * w
        convert_to_Qt_format = QImage(rgb_image.data, w, h, bytes_per_line, QImage.Format.Format_RGB888)
        p = convert_to_Qt_format.scaled(640, 480, Qt.AspectRatioMode.KeepAspectRatio)
        self.image_label.setPixmap(QPixmap.fromImage(p))

    @pyqtSlot(str, float)
    def update_prediction_text(self, letter, conf):
        self.pred_label.setText(f"Detecteer: {letter} ({int(conf*100)}%)")
        

    @pyqtSlot(int, int)
    def update_game_state(self, index, hold_count):
        target = self.thread.target_word
        
        # Check Win
        if index >= len(target):
            self.game_status_label.setText(f"Correct gespeld: {target}")
            self.game_status_label.setStyleSheet("color: #00ff00;") # Green
            self.hold_bar.setValue(HOLD_FRAMES)
            return

        # HTML Formatting for coloring letters
        # Completed letters = Green, Current = Yellow, Future = Grey
        formatted_text = ""
        for i, char in enumerate(target):
            if i < index:
                formatted_text += f"<span style='color: #00ff00;'>{char} </span>"
            elif i == index:
                formatted_text += f"<span style='color: #ffa500; text-decoration: underline;'>{char} </span>"
            else:
                formatted_text += f"<span style='color: #888;'>{char} </span>"
        
        self.game_status_label.setText(formatted_text)
        self.hold_bar.setValue(hold_count)



if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = SignLanguageApp()
    window.show()
    sys.exit(app.exec())