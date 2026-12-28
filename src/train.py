# sample from: train.py

from src.model import build_cnn_model, save_model
from src.preprocess import get_data_generators
import os

# Configuration
DATA_DIR = 'Dataset'
IMG_SIZE = 128
BATCH_SIZE = 32
EPOCHS = 50 # Increase this for better results

def train_main():
    """Main function to load data, build, train, and save the CNN model."""
    print("--- Starting Model Training Process ---")
    
    # 1. Check for Data
    if not os.path.isdir(DATA_DIR):
        print(f"Error: Directory '{DATA_DIR}' not found. Please populate the 'Dataset' folder.")
        print("Expected structure: Dataset/Plastic, Dataset/Paper, etc.")
        return

    # 2. Load Data Generators
    train_gen, val_gen, class_names = get_data_generators(DATA_DIR, IMG_SIZE, BATCH_SIZE)
    num_classes = len(class_names)
    input_shape = (IMG_SIZE, IMG_SIZE, 3) # (Height, Width, Color Channels)

    if num_classes < 2:
        print("Error: Need at least 2 classes of images to train.")
        return

    print(f"Classes found: {class_names}")
    print(f"Total training samples: {train_gen.n}")
    print(f"Total validation samples: {val_gen.n}")

    # 3. Build Model
    model = build_cnn_model(input_shape, num_classes)
    model.summary()

    
    # 4. Train Model
    print("Starting training...")
    history = model.fit(
        train_gen,
        epochs=EPOCHS,
        validation_data=val_gen
    )

    # 5. Save Model and Class Names (for later use)
    save_model(model, 'models/waste_cnn.h5')
    
    # Save the class names so the inference script knows the order
    with open('models/class_names.txt', 'w') as f:
        f.write('\n'.join(class_names))
    
    print("Training process finished and model saved.")

if __name__ == '__main__':
    train_main()