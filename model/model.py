import tensorflow as tf
from tensorflow.keras import layers, Model

def build_transfer_learning_model(input_shape=(224, 224, 3)):
    # MobileNetV2 logic from your absolute_final script
    base_model = tf.keras.applications.MobileNetV2(input_shape=input_shape, include_top=False, weights='imagenet')
    base_model.trainable = False
    
    model = tf.keras.Sequential([
        base_model,
        layers.Conv2D(filters=32, kernel_size=3, activation='relu'),
        layers.GlobalAveragePooling2D(),
        layers.Dense(units=2, activation='softmax')
    ])
    return model

def build_custom_cnn(input_shape):
    # Sequential logic from your 1D_and_2D script
    model = tf.keras.Sequential([
        layers.Input(shape=input_shape),
        layers.Conv1D(64, 3, activation='relu'),
        layers.MaxPooling1D(2),
        layers.Flatten(),
        layers.Dense(1, activation='sigmoid')
    ])
    return model