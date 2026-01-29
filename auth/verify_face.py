from deepface import DeepFace
import numpy as np
import os

USER_ID = "user_001"
LOGIN_IMAGE = "images/login.jpg"
EMBEDDING_PATH = f"embeddings/{USER_ID}.npy"

print("Starting face verification...")

# Check if registered face exists
if not os.path.exists(EMBEDDING_PATH):
    print("❌ No registered face found. Please register first.")
    exit()

# Load stored embedding
stored_embedding = np.load(EMBEDDING_PATH)

# Extract embedding from login image
result = DeepFace.represent(
    img_path=LOGIN_IMAGE,
    model_name="ArcFace",
    detector_backend="opencv",
    enforce_detection=True
)

new_embedding = np.array(result[0]["embedding"])

# Cosine distance function (more secure than Euclidean)
def cosine_distance(a, b):
    return 1 - np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))

distance = cosine_distance(stored_embedding, new_embedding)

THRESHOLD = 0.4  # Strict threshold to avoid false acceptance

print("Cosine Distance:", distance)

if distance < THRESHOLD:
    print("✅ Identity verified. Access granted.")
else:
    print("❌ Verification failed. Access denied.")
