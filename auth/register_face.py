from deepface import DeepFace
import numpy as np
import os

IMAGE_PATH = "images/register.jpg"
USER_ID = "user_001"
SAVE_DIR = "embeddings"

os.makedirs(SAVE_DIR, exist_ok=True)

print("Starting face registration...")

result = DeepFace.represent(
    img_path=IMAGE_PATH,
    model_name="ArcFace",
    detector_backend="opencv",
    enforce_detection=True
)

embedding = np.array(result[0]["embedding"])
np.save(f"{SAVE_DIR}/{USER_ID}.npy", embedding)

print("Face registered successfully.")
