# ============================================
# ml_analysis.py — Photo Analysis using ML
# No paid API needed — runs on your device
# ============================================

import cv2
import numpy as np
from sklearn.cluster import KMeans
from PIL import Image
import os

# ============================================
# FUNCTION 1 — Detect Dominant Colours
# Uses KMeans Clustering (ML concept)
# ============================================
def detect_colours(image_path, num_colours=3):
    try:
        # Read the image using OpenCV
        image = cv2.imread(image_path)

        # Convert from BGR to RGB (OpenCV reads as BGR by default)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        # Resize image to make processing faster
        image = cv2.resize(image, (150, 150))

        # Reshape image into a list of pixels
        # Each pixel is [R, G, B]
        pixels = image.reshape(-1, 3)

        # Apply KMeans ML algorithm
        # It groups pixels into colour clusters
        kmeans = KMeans(n_clusters=num_colours, random_state=42, n_init=10)
        kmeans.fit(pixels)

        # Get the dominant colours
        colours = kmeans.cluster_centers_.astype(int)

        # Convert RGB values to colour names
        colour_names = []
        for colour in colours:
            name = rgb_to_colour_name(colour[0], colour[1], colour[2])
            colour_names.append(name)

        return colour_names

    except Exception as e:
        return ["Could not detect colours"]


# ============================================
# FUNCTION 2 — Convert RGB to Colour Name
# Simple rule-based colour naming
# ============================================
def rgb_to_colour_name(r, g, b):
    # Black
    if r < 50 and g < 50 and b < 50:
        return "Black"
    # White
    if r > 200 and g > 200 and b > 200:
        return "White"
    # Red
    if r > 150 and g < 80 and b < 80:
        return "Red"
    # Green
    if g > 150 and r < 100 and b < 100:
        return "Green"
    # Blue
    if b > 150 and r < 100 and g < 100:
        return "Blue"
    # Yellow
    if r > 180 and g > 180 and b < 80:
        return "Yellow"
    # Orange
    if r > 180 and g > 100 and b < 80:
        return "Orange"
    # Pink
    if r > 180 and g < 120 and b > 120:
        return "Pink"
    # Purple
    if r > 100 and g < 80 and b > 130:
        return "Purple"
    # Brown
    if r > 100 and g < 80 and b < 60:
        return "Brown"
    # Gray
    if abs(int(r) - int(g)) < 30 and abs(int(g) - int(b)) < 30:
        return "Gray"
    # Default
    return f"Mixed (R:{r} G:{g} B:{b})"


# ============================================
# FUNCTION 3 — Detect Skin Tone
# Looks at face/skin region specifically
# ============================================
def detect_skin_tone(image_path):
    try:
        image = cv2.imread(image_path)
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        # Convert to HSV for better skin detection
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

        # Skin colour range in HSV
        lower_skin = np.array([0, 20, 70], dtype=np.uint8)
        upper_skin = np.array([20, 255, 255], dtype=np.uint8)

        # Create mask for skin pixels
        skin_mask = cv2.inRange(hsv, lower_skin, upper_skin)
        skin_pixels = image_rgb[skin_mask > 0]

        if len(skin_pixels) == 0:
            return "Could not detect skin tone"

        # Average skin colour
        avg = skin_pixels.mean(axis=0).astype(int)
        r, g, b = avg[0], avg[1], avg[2]

        # Classify skin tone
        brightness = (r + g + b) / 3
        if brightness > 200:
            return "Very Fair"
        elif brightness > 170:
            return "Fair"
        elif brightness > 140:
            return "Medium / Wheatish"
        elif brightness > 110:
            return "Olive / Tan"
        elif brightness > 80:
            return "Brown"
        else:
            return "Dark Brown"

    except Exception as e:
        return "Could not detect skin tone"


# ============================================
# FUNCTION 4 — Suggest Dress Style
# Rule-based suggestions from your database
# ============================================
def suggest_style(colours):
    suggestions = []

    colour_str = " ".join(colours).lower()

    # Suggestions based on detected colours
    if "red" in colour_str:
        suggestions.append("Red works great for festivals and parties. Pair with gold jewellery.")
        suggestions.append("Currently trending: Red Anarkali suits, Red sarees for weddings.")

    if "blue" in colour_str:
        suggestions.append("Blue is versatile — great for casual and formal occasions.")
        suggestions.append("Trending: Navy blue kurtas for men, Royal blue dresses for women.")

    if "black" in colour_str:
        suggestions.append("Black is always elegant. Works for formal and party wear.")
        suggestions.append("Trending: Black co-ord sets, Black formal shirts with trousers.")

    if "white" in colour_str:
        suggestions.append("White gives a fresh and clean look. Perfect for summers.")
        suggestions.append("Trending: White linen kurtas, White western dresses.")

    if "green" in colour_str:
        suggestions.append("Green is very trendy right now especially in Indian fashion.")
        suggestions.append("Trending: Bottle green sarees, Olive green jackets.")

    if "yellow" in colour_str:
        suggestions.append("Yellow is bright and cheerful — great for daytime events.")
        suggestions.append("Trending: Mustard yellow suits, Yellow floral dresses.")

    if "pink" in colour_str:
        suggestions.append("Pink is always in style — from soft pastels to hot pink.")
        suggestions.append("Trending: Dusty rose lehengas, Hot pink western tops.")

    if "orange" in colour_str:
        suggestions.append("Orange is bold and eye-catching — great for festive occasions.")
        suggestions.append("Trending: Orange ethnic wear, Terracotta tones for casual wear.")

    # Default suggestion if no specific match
    if not suggestions:
        suggestions.append("Try pairing neutral colours with one bright accent colour.")
        suggestions.append("Currently trending: Pastel tones, Earth tones, and Monochrome looks.")

    return suggestions


# ============================================
# MAIN FUNCTION — Analyse Full Photo
# Called from app.py when user uploads image
# ============================================
def analyse_photo(image_path):
    result = {}

    # 1. Detect dominant colours in photo
    colours = detect_colours(image_path, num_colours=3)
    result["dominant_colours"] = colours

    # 2. Detect skin tone
    skin = detect_skin_tone(image_path)
    result["skin_tone"] = skin

    # 3. Get style suggestions based on colours
    suggestions = suggest_style(colours)
    result["style_suggestions"] = suggestions

    # 4. Build full answer text
    answer = "=== Photo Analysis Result ===\n\n"
    answer += f"Dominant Colours: {', '.join(colours)}\n"
    answer += f"Skin Tone: {skin}\n\n"
    answer += "Style Suggestions:\n"
    for i, s in enumerate(suggestions, 1):
        answer += f"{i}. {s}\n"

    result["answer"] = answer
    return result
