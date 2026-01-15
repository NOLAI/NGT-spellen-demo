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

CONFIDENCE_THRESHOLD = 0.65
SEQUENCE_LENGTH = 30  # CHANGED BACK TO 30 (Critical for model shape)
HOLD_FRAMES = 20      # ~0.7 seconds to confirm


# --- WORKER THREAD ---
class VideoThread(QThread):
    change_pixmap_signal = pyqtSignal(np.ndarray)
    update_prediction_signal = pyqtSignal(str, float)
    update_game_signal = pyqtSignal(int, int)

    def __init__(self):
        super().__init__()
        self._run_flag = True
        self.target_word = ""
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
            print(f"CRITICAL ERROR LOADING MODEL: {e}")
            return

        # 2. Setup MediaPipe
        mp_hands = mp.solutions.hands
        mp_drawing = mp.solutions.drawing_utils
        
        # Use Index 0 for Mac Webcam (Change to 1 if needed)
        cap = cv2.VideoCapture(0)

        with mp_hands.Hands(model_complexity=0, min_detection_confidence=0.5, min_tracking_confidence=0.5) as hands:
            while self._run_flag:
                ret, frame = cap.read()
                if not ret:
                    break

                # Process Frame
                frame = cv2.flip(frame, 1)
                image_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                image_rgb.flags.writeable = False
                results = hands.process(image_rgb)
                
                # Draw Landmarks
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
                top_3_letters = []

                if len(self.sequence) == SEQUENCE_LENGTH:
                    input_data = np.array(self.sequence, dtype=np.float32)
                    input_data = np.expand_dims(input_data, axis=0)
                    
                    # Run Inference
                    net.setInput(input_data)
                    prediction = net.forward()[0] # Get probabilities

                    # 1. Best Prediction
                    best_idx = np.argmax(prediction)
                    confidence = prediction[best_idx]

                    # 2. Top 3 Predictions (For Robustness)
                    # Get indices of top 3
                    top_3_indices = prediction.argsort()[-3:][::-1]
                    # Decode to letters (e.g., ['N', 'M', 'S'])
                    top_3_letters = label_encoder.inverse_transform(top_3_indices)

                    # Smoothing Logic (Using Best Prediction)
                    if confidence > CONFIDENCE_THRESHOLD:
                        p_letter = label_encoder.inverse_transform([best_idx])[0]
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

                # --- SPELLING GAME LOGIC (ROBUST) ---
                if self.is_playing and self.target_word:
                    # Check if game is done
                    if self.current_letter_index < len(self.target_word):
                        target_char = self.target_word[self.current_letter_index]
                        
                        # Handle spaces automatically
                        if target_char == ' ':
                            self.current_letter_index += 1
                        
                        else:
                            is_match = False

                            # 1. Check: Is het de absolute winnaar? (Smoothed prediction)
                            if current_pred == target_char:
                                is_match = True
                            
                            # 2. Check: Top-3 "Vergevingsgezindheid" (Forgiveness)
                            # MAAR: Alleen voor statische letters! 
                            # Z en J zijn bewegingen, die moeten 'echt' herkend worden (Check 1).
                            elif target_char not in ['Z', 'J']: 
                                if target_char in top_3_letters and confidence > 0.4:
                                    is_match = True

                            # OPTIE B: Als je Z toch in Top-3 wilt, maar strenger:
                            # elif target_char == 'Z' and target_char in top_3_letters and confidence > 0.8:
                            #     is_match = True

                            if is_match:
                                self.frame_hold_counter += 1
                            else:
                                self.frame_hold_counter = 0 
                        
                        # Confirm Letter if held long enough
                        if self.frame_hold_counter >= HOLD_FRAMES:
                            self.current_letter_index += 1
                            self.frame_hold_counter = 0
                    
                    self.update_game_signal.emit(self.current_letter_index, self.frame_hold_counter)

                self.change_pixmap_signal.emit(frame)
        
        cap.release()

    def stop(self):
        self._run_flag = False
        self.wait()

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


# --- INSTRUCTIONS POP-UP WINDOW ---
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

        # Instructions Text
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
        close_btn.clicked.connect(self.accept) 
        layout.addWidget(close_btn)

        self.setLayout(layout)


# --- MAIN GUI ---
class SignLanguageApp(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("NOLAI Gebarentaal Letter Speller")
        self.setStyleSheet("background-color: #ffffff; color: #000000;")
        # Set full screen size logic if needed, or fixed
        self.resize(1200, 800)

        # Layouts
        main_widget = QWidget()
        self.setCentralWidget(main_widget)
        main_layout = QHBoxLayout() 
        main_layout.setContentsMargins(20, 20, 20, 20)
        
        # --- LEFT COLUMN (Video, Instr, Logo) ---
        video_container = QWidget()
        video_layout = QVBoxLayout()
        
        # 1. Video
        self.image_label = QLabel("Camera Feed Laden...")
        self.image_label.setFixedSize(640, 360)
        self.image_label.setStyleSheet("""
            QLabel {
                border: 4px solid #bfbfbf; 
                border-radius: 20px; 
                background-color: #bfbfbf;
                padding: 4px;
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
            self.logo_label.setText("NOLAI Logo")
            self.logo_label.setStyleSheet("color: #009B90; font-weight: bold;")
        
        # Assemble Left Layout
        video_layout.addWidget(self.image_label)       
        video_layout.addStretch()                      
        video_layout.addWidget(self.instr_btn, alignment=Qt.AlignmentFlag.AlignLeft) 
        video_layout.addStretch()                      
        video_layout.addWidget(self.logo_label)        
        video_container.setLayout(video_layout)

        # --- RIGHT COLUMN (Game Controls) ---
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
        # Load Ref Image
        pixmap = QPixmap(REF_IMAGE_PATH)
        if not pixmap.isNull():
            self.ref_label.setPixmap(pixmap)
        else:
            self.ref_label.setText("Image not found.\nPlace 'ngt_two.png'")
            self.ref_label.setStyleSheet("background-color: #ccc; padding: 10px;")

        # 2. Detected Label Box
        self.detected_frame = QFrame()
        self.detected_frame.setStyleSheet("""
            QFrame { background-color: #f0f0f0; border-radius: 8px; border: 1px solid #ddd; }
        """)
        det_layout = QVBoxLayout()
        
        self.pred_label = QLabel("Detecteer: ...")
        self.pred_label.setFont(QFont("Arial", 16))
        self.pred_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.pred_label.setStyleSheet("border: none; color: #333;")
        det_layout.addWidget(self.pred_label)
        self.detected_frame.setLayout(det_layout)

        # 3. Game Status (The Word)
        self.game_status_label = QLabel("Klaar om te starten")
        self.game_status_label.setFont(QFont("Courier New", 24, QFont.Weight.Bold))
        self.game_status_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.game_status_label.setWordWrap(True)
        self.game_status_label.setStyleSheet("color: #009B90; margin-top: 20px;")

        # 4. Progress Bar 
        self.hold_bar = QProgressBar()
        self.hold_bar.setMaximum(HOLD_FRAMES)
        self.hold_bar.setTextVisible(False)
        self.hold_bar.setStyleSheet("""
            QProgressBar { border: 2px solid grey; border-radius: 5px; text-align: center; }
            QProgressBar::chunk { background-color: #00ff00; width: 20px; }
        """)
        self.hold_bar.hide() # Hidden initially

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

        # Assemble Right Layout
        controls_layout.addWidget(self.ref_label)
        controls_layout.addSpacing(15)
        controls_layout.addWidget(self.detected_frame)
        controls_layout.addWidget(self.game_status_label)
        controls_layout.addWidget(self.hold_bar)
        controls_layout.addSpacing(20) 
        controls_layout.addStretch()
        controls_layout.addWidget(self.input_field)
        controls_layout.addWidget(self.start_btn)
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
            self.hold_bar.show()

    def open_instructions(self):
        dialog = InstructionsDialog(self)
        dialog.exec()

    @pyqtSlot(np.ndarray)
    def update_image(self, cv_img):
        rgb_image = cv2.cvtColor(cv_img, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb_image.shape
        bytes_per_line = ch * w
        convert_to_Qt_format = QImage(rgb_image.data, w, h, bytes_per_line, QImage.Format.Format_RGB888)
        p = convert_to_Qt_format.scaled(640, 360, Qt.AspectRatioMode.KeepAspectRatio)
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

        # HTML Formatting
        formatted_text = ""
        for i, char in enumerate(target):
            if i < index:
                # Completed letters (Green)
                formatted_text += f"<span style='color: #00ff00;'>{char} </span>"
            elif i == index:
                # Current letter (Orange + Underline)
                formatted_text += f"<span style='color: #ffa500; text-decoration: underline;'>{char} </span>"
            else:
                # Future letters (Grey)
                formatted_text += f"<span style='color: #888;'>{char} </span>"
        
        self.game_status_label.setText(formatted_text)
        self.hold_bar.setValue(hold_count)


if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = SignLanguageApp()
    window.show()
    sys.exit(app.exec())