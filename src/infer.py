# sample from: infer.py

import numpy as np
import cv2
import os
from src.model import load_classification_model

# Configuration
IMG_SIZE = 128

def load_class_names(path: str = 'models/class_names.txt'):
    """Loads the class names used during training."""
    try:
        with open(path, 'r') as f:
            return [line.strip() for line in f.readlines()]
    except FileNotFoundError:
        print(f"Warning: Class names file not found at {path}. Model inference will not work properly.")
        return None

def preprocess_image(image_data: np.ndarray):
    """
    Preprocesses a single image for prediction.
    - Resizes to the model's expected size (IMG_SIZE).
    - Normalizes the pixel values.
    - Adds a batch dimension (required by the model).
    """
    # Resize and convert to RGB (if not already)
    processed_img = cv2.resize(image_data, (IMG_SIZE, IMG_SIZE))
    
    # Normalize pixel values to 0-1
    processed_img = processed_img / 255.0
    
    # Add batch dimension (1, IMG_SIZE, IMG_SIZE, 3)
    processed_img = np.expand_dims(processed_img, axis=0)
    
    return processed_img

def predict_waste_class(model, image_data: np.ndarray, class_names: list):
    """
    Runs inference on the preprocessed image.
    """
    if model is None or class_names is None:
        return "Model Error", 0.0

    processed_img = preprocess_image(image_data)
    
    # Prediction
    predictions = model.predict(processed_img, verbose=0)
    
    # Get the class with the highest probability
    predicted_class_index = np.argmax(predictions[0])
    confidence = np.max(predictions[0])
    
    predicted_class = class_names[predicted_class_index]
    
    return predicted_class, confidence