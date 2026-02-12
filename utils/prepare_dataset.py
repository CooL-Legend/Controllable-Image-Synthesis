import cv2
import os
from PIL import Image
import numpy as np

def prepare_data(input_dir, output_dir):
    os.makedirs(output_dir, exist_ok=True)
    for filename in os.listdir(input_dir):
        if filename.endswith((".jpg", ".png")):
            # 1. Load Image
            img = cv2.imread(os.path.join(input_dir, filename))
            # 2. Extract Canny Edges
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            edges = cv2.Canny(gray, 100, 200)
            # 3. Invert if you want black lines on white (optional)
            # edges = cv2.bitwise_not(edges) 
            # 4. Save
            cv2.imwrite(os.path.join(output_dir, filename), edges)

# Run this on your raw images
# Paths are now relative to the project root
prepare_data("data/training/raw_shoes", "data/training/sketches")