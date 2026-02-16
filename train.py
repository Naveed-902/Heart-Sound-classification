import tensorflow as tf
from model import build_transfer_learning_model

# Training parameters from your scripts
BATCH_SIZE = 32
IMG_SHAPE = (224, 224, 3)

def train_pipeline(data_dir):
    datagen_kwargs = dict(rescale=1./255, validation_split=.10)
    train_datagen = tf.keras.preprocessing.image.ImageDataGenerator(
        rotation_range=40, horizontal_flip=True, **datagen_kwargs)
    
    train_generator = train_datagen.flow_from_directory(
        data_dir, subset="training", target_size=(224, 224), batch_size=BATCH_SIZE)
    
    model = build_transfer_learning_model(IMG_SHAPE)
    model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
    
    model.fit(train_generator, epochs=50)
    return model

if __name__ == "__main__":
    # Path setup
    train_pipeline('data/train')