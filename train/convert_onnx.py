import os
os.environ['KERAS_BACKEND'] = 'tensorflow'
import keras
import shutil
import subprocess

# --- Constants ---
MODEL_PATH = 'sign_language_model.keras'
TEMP_SAVED_MODEL = 'temp_tf_export'
ONNX_PATH = 'sign_language_model.onnx'

# 1. Load the Keras 3 model
print("Loading Keras model...")
try:
    model = keras.models.load_model(MODEL_PATH)
except Exception as e:
    print(f"Error loading model: {e}")
    exit()

# 2. Export as a TensorFlow SavedModel (Standard Format)
# This removes the Keras 3 wrapper that confuses tf2onnx
print(f"Exporting to intermediate directory: {TEMP_SAVED_MODEL}...")
if os.path.exists(TEMP_SAVED_MODEL):
    shutil.rmtree(TEMP_SAVED_MODEL)

model.export(TEMP_SAVED_MODEL)

# 3. Convert the SavedModel directory to ONNX
# We run this as a subprocess command to ensure it handles the directory correctly
print("Converting to ONNX...")
try:
    subprocess.run([
        "python", "-m", "tf2onnx.convert",
        "--saved-model", TEMP_SAVED_MODEL,
        "--output", ONNX_PATH,
        "--opset", "13" # Standard compatibility version
    ], check=True)
    
    print(f"\nSUCCESS! Saved as '{ONNX_PATH}'")

except subprocess.CalledProcessError as e:
    print(f"\nConversion failed: {e}")

# 4. Cleanup
if os.path.exists(TEMP_SAVED_MODEL):
    shutil.rmtree(TEMP_SAVED_MODEL)
    print("Cleanup complete.")