import numpy as np
import os
import pickle
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
os.environ['KERAS_BACKEND'] = 'tensorflow' # Crucial for Keras 3
import keras
from keras.utils import to_categorical
from keras.models import Sequential
from keras.layers import LSTM, Dense, Dropout
from keras.callbacks import EarlyStopping, TensorBoard
from keras.optimizers import Adam


# --- 1. Settings & Constants ---

# Path to the collected data
DATA_PATH = 'collect/sequences'

# Get all folder names in DATA_PATH (which are our labels)
# This is more robust than hardcoding 'A', 'B', etc.
actions = np.array([d for d in os.listdir(DATA_PATH) if os.path.isdir(os.path.join(DATA_PATH, d))])
print(f"Found actions: {actions}")

# Number of frames per sequence (must match collection script)
sequence_length = 30

# --- 2. Load and Process Data ---

sequences, labels = [], []

print("Loading data...")
for action in actions:
    action_path = os.path.join(DATA_PATH, action)
    
    # Get all .npy files for this action
    for seq_file in os.listdir(action_path):
        if seq_file.endswith('.npy'):
            # Load the (30, 63) sequence
            res = np.load(os.path.join(action_path, seq_file))
            sequences.append(res)
            labels.append(action)

print(f"Loaded {len(sequences)} sequences.")

# Convert lists to NumPy arrays
X = np.array(sequences)
y = np.array(labels)

# --- 3. CRITICAL: Data Normalization ---
# We must normalize the data to be translation and scale invariant.

print("Normalizing data...")

# Reshape X to (num_samples, 30, 21, 3) to easily access landmarks
num_samples, num_frames, num_features = X.shape
X_reshaped = X.reshape(num_samples, num_frames, 21, 3) # 21 landmarks, 3 coords (x,y,z)

# 1. Translation Invariance: Subtract the wrist (landmark 0)
# Shape of wrist_data: (num_samples, 30, 1, 3)
wrist_data = X_reshaped[:, :, 0:1, :] 

# Use numpy broadcasting to subtract wrist from all landmarks
X_normalized = X_reshaped - wrist_data

# 2. Scale Invariance: Divide by the max absolute value per sample
for i in range(num_samples):
    sample = X_normalized[i]
    max_val = np.max(np.abs(sample))
    if max_val == 0: # Avoid division by zero for empty frames
        max_val = 1
    X_normalized[i] = sample / max_val

# Reshape back to (num_samples, 30, 63) for the LSTM
X = X_normalized.reshape(num_samples, num_frames, num_features)
print("Data normalized.")

# --- 4. Label Encoding ---

# Convert string labels (A, B, J...) to integers (0, 1, 9...)
label_encoder = LabelEncoder()
y_encoded = label_encoder.fit_transform(y)

# IMPORTANT: Save the label encoder
# We need this in Phase 3 to map model predictions (e.g., 9) back to letters (e.g., 'J')
with open('label_encoder.pkl', 'wb') as f:
    pickle.dump(label_encoder, f)
print("Label encoder saved to 'label_encoder.pkl'")

# One-hot encode the integer labels
# (e.g., 9 -> [0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, ...])
y_categorical = to_categorical(y_encoded)
num_classes = len(actions)

# --- 5. Split Data ---

print("Splitting data into training and testing sets...")
# Stratify ensures both sets have a proportional representation of all classes
X_train, X_test, y_train, y_test = train_test_split(
    X, y_categorical, 
    test_size=0.2,       # 20% for testing
    random_state=42,     # For reproducibility
    stratify=y_categorical # CRUCIAL for balanced splits
)

# --- 6. Define the LSTM Model ---

print("Building the LSTM model...")
input_shape = (sequence_length, 63)

model = Sequential()
model.add(keras.Input(shape=input_shape))

# BOOST: Increase first layer from 64 to 128
model.add(LSTM(128, return_sequences=True, unroll=True)) 
model.add(Dropout(0.2))

# Keep this powerful middle layer
model.add(LSTM(128, return_sequences=True, unroll=True))
model.add(Dropout(0.2))

# Keep the final layer
model.add(LSTM(64, return_sequences=False, unroll=True))
model.add(Dropout(0.2))

model.add(Dense(64, activation='relu'))
model.add(Dense(num_classes, activation='softmax'))

model.summary()

# --- 7. Compile and Train ---

# Callbacks for advanced training
log_dir = os.path.join('Logs')
tb_callback = TensorBoard(log_dir=log_dir) # For visualizing training in TensorBoard
early_stop = EarlyStopping(
    monitor='val_loss',  # Stop if validation loss stops improving
    patience=15,         # Wait 15 epochs
    restore_best_weights=True # Keep the best model, not the last
)

model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=0.001), 
    loss='categorical_crossentropy', 
    metrics=['accuracy']
)

print("\n--- Starting Model Training ---")

history = model.fit(
    X_train, y_train,
    epochs=300, # Set a high number, EarlyStopping will find the best
    batch_size=32,
    validation_data=(X_test, y_test),
    callbacks=[tb_callback, early_stop]
)

print("--- Training Complete ---")

# --- 8. Save the Model ---

# Use the modern .keras format for saving
model.save('sign_language_model.keras')
print("Model saved as 'sign_language_model.keras'")

# --- 9. Evaluate on Test Data ---

print("\nEvaluating model on test data...")
results = model.evaluate(X_test, y_test)
print(f"Test Loss: {results[0]:.4f}")
print(f"Test Accuracy: {results[1]:.4f}")