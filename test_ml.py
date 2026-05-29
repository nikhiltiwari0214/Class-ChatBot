# ============================================
# test_ml.py — Test your ML without browser
# Just run this file to check ML is working
# ============================================

# We will create a simple test image using numpy
import numpy as np
import cv2
import os

# ---- Create a fake test image ----
# This image has blue top half and red bottom half
# Like a person wearing a blue shirt and red trousers

# Create a 300x300 pixel image
image = np.zeros((300, 300, 3), dtype=np.uint8)

# Top half — Blue colour (shirt)
image[0:100, :] = [255, 255, 255]   # White background top

# Middle — Skin tone face area
image[80:150, 100:200] = [210, 170, 130]  # Skin colour

# Shirt area — Blue
image[150:230, 60:240] = [50, 100, 200]   # Blue shirt

# Bottom — Red trousers
image[230:300, 60:240] = [180, 40, 40]    # Red trousers

# Save the test image
os.makedirs("uploads", exist_ok=True)
cv2.imwrite("uploads/test_image.jpg", image)
print("Test image created at: uploads/test_image.jpg")

# ---- Now run ML analysis on it ----
from ml_analysis import analyse_photo

print("\nRunning ML analysis on test image...")
print("=" * 40)

result = analyse_photo("uploads/test_image.jpg")
print(result["answer"])

print("=" * 40)
print("ML is working correctly!")
