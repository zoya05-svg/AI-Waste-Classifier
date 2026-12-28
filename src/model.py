# sample from: model.py

from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
import os

def build_cnn_model(input_shape: tuple, num_classes: int):
    """
    Defines the Convolutional Neural Network (CNN) architecture.
    """
    model = Sequential([
        # 1st Convolution Block
        Conv2D(32, (3, 3), activation='relu', input_shape=input_shape),
        MaxPooling2D((2, 2)),
        
        # 2nd Convolution Block
        Conv2D(64, (3, 3), activation='relu'),
        MaxPooling2D((2, 2)),
        
        # 3rd Convolution Block
        Conv2D(128, (3, 3), activation='relu'),
        MaxPooling2D((2, 2)),
        
        # Flattening and Dense Layers
        Flatten(),
        Dense(512, activation='relu'),
        Dropout(0.5),
        Dense(num_classes, activation='softmax') # Output layer
    ])
    
    # Compile the model
    model.compile(optimizer='adam',
                  loss='categorical_crossentropy',
                  metrics=['accuracy'])
    
    return model

def save_model(model, path: str = 'models/waste_cnn.h5'):
    """Saves the trained model to the specified path."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    model.save(path)
    print(f"Model saved to {path}")

def load_classification_model(path: str = 'models/waste_cnn.h5'):
    """Loads the trained classification model."""
    try:
        return load_model(path)
    except FileNotFoundError:
        print(f"Error: Model file not found at {path}. Please train the model first.")
        return None