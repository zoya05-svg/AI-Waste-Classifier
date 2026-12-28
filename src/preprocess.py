# sample from: preprocess.py

from tensorflow.keras.preprocessing.image import ImageDataGenerator

def get_data_generators(data_dir: str = 'Dataset', img_size: int = 128, batch_size: int = 32):
    """
    Creates ImageDataGenerators for data loading and augmentation.
    """
    # Rescale for normalization and apply augmentation (rotation, zoom, flip)
    train_datagen = ImageDataGenerator(
        rescale=1./255,
        rotation_range=20,
        zoom_range=0.2,
        horizontal_flip=True,
        validation_split=0.2 # Use 20% of the data for validation
    )

    # Training Data Generator
    train_generator = train_datagen.flow_from_directory(
        data_dir,
        target_size=(img_size, img_size),
        batch_size=batch_size,
        class_mode='categorical',
        subset='training' # Specify training subset
    )

    # Validation Data Generator
    validation_generator = train_datagen.flow_from_directory(
        data_dir,
        target_size=(img_size, img_size),
        batch_size=batch_size,
        class_mode='categorical',
        subset='validation' # Specify validation subset
    )
    
    # Get the class names for inference later
    class_names = list(train_generator.class_indices.keys())

    return train_generator, validation_generator, class_names