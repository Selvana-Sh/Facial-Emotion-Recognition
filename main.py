from keras.src.legacy.preprocessing.image import ImageDataGenerator
from keras.models import Sequential, load_model
from keras.layers import Dense, Dropout, Flatten, Conv2D, MaxPooling2D, BatchNormalization, Activation
from keras.optimizers import Adam
from keras.callbacks import ReduceLROnPlateau, EarlyStopping, ModelCheckpoint
from sklearn.metrics import classification_report
import numpy as np
import os

train_data_dir = 'data/train/'
validation_data_dir = 'data/test/'

# Data generators
train_datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=15,
    shear_range=0.1,
    zoom_range=0.1,
    horizontal_flip=True,
    width_shift_range=0.1,
    height_shift_range=0.1,
    fill_mode='nearest')

validation_datagen = ImageDataGenerator(rescale=1./255)

train_generator = train_datagen.flow_from_directory(
    train_data_dir,
    color_mode='grayscale',
    target_size=(48, 48),
    batch_size=64,
    class_mode='categorical',
    shuffle=True)

validation_generator = validation_datagen.flow_from_directory(
    validation_data_dir,
    color_mode='grayscale',
    target_size=(48, 48),
    batch_size=64,
    class_mode='categorical',
    shuffle=False)

class_labels = ['Angry', 'Disgust', 'Fear', 'Happy', 'Neutral', 'Sad', 'Surprise']

class_weight_dict = {
    0: 2.0,   
    1: 10.0,  
    2: 3.5,   
    3: 0.5,   
    4: 1.5,  
    5: 2.0,   
    6: 2.0,  
}
print("Class weights:", class_weight_dict)

# Model
model = Sequential()

# Block 1 — output: 24×24×64
model.add(Conv2D(64, (3, 3), padding='same', input_shape=(48, 48, 1)))
model.add(BatchNormalization())
model.add(Activation('relu'))
model.add(Conv2D(64, (3, 3), padding='same'))
model.add(BatchNormalization())
model.add(Activation('relu'))
model.add(MaxPooling2D(pool_size=(2, 2)))
model.add(Dropout(0.25))

# Block 2 — output: 12×12×128
model.add(Conv2D(128, (3, 3), padding='same'))
model.add(BatchNormalization())
model.add(Activation('relu'))
model.add(Conv2D(128, (3, 3), padding='same'))
model.add(BatchNormalization())
model.add(Activation('relu'))
model.add(MaxPooling2D(pool_size=(2, 2)))
model.add(Dropout(0.25))

# Block 3 — output: 6×6×256
model.add(Conv2D(256, (3, 3), padding='same'))
model.add(BatchNormalization())
model.add(Activation('relu'))
model.add(Conv2D(256, (3, 3), padding='same'))
model.add(BatchNormalization())
model.add(Activation('relu'))
model.add(MaxPooling2D(pool_size=(2, 2)))
model.add(Dropout(0.25))

# Fully connected — 6×6×256 = 9216
model.add(Flatten())
model.add(Dense(1024, activation='relu'))
model.add(BatchNormalization())
model.add(Dropout(0.5))
model.add(Dense(512, activation='relu'))
model.add(BatchNormalization())
model.add(Dropout(0.5))

# Output
model.add(Dense(7, activation='softmax'))

model.compile(
    optimizer=Adam(learning_rate=0.001),
    loss='categorical_crossentropy',
    metrics=['accuracy'])

print(model.summary())

# Count images 
num_train_imgs = sum(len(files) for _, _, files in os.walk("data/train"))
num_test_imgs  = sum(len(files) for _, _, files in os.walk("data/test"))
print(f"\n{num_train_imgs} train images")
print(f"{num_test_imgs} test images")

# Callbacks
callbacks = [
    ReduceLROnPlateau(
        monitor='val_loss',
        factor=0.5,
        patience=4,
        min_lr=1e-6,
        verbose=1),
    EarlyStopping(
        monitor='val_accuracy',
        patience=20,
        restore_best_weights=True,
        verbose=1),
    ModelCheckpoint(
        'best_model.h5',
        monitor='val_accuracy',
        save_best_only=True,
        verbose=1)
]

# Train 
history = model.fit(
    train_generator,
    steps_per_epoch=num_train_imgs // 64,
    epochs=100,
    validation_data=validation_generator,
    validation_steps=num_test_imgs // 64,
    callbacks=callbacks,
    class_weight=class_weight_dict)

model.save('model_file_final_2.h5')

# Evaluation 
print("\nLoading best model for evaluation...")
best_model = load_model('best_model.h5')

validation_generator.reset()
y_pred = best_model.predict(
    validation_generator,
    steps=num_test_imgs // 64 + 1,
    verbose=1)

y_pred_classes = np.argmax(y_pred, axis=1)
y_true = validation_generator.classes[:len(y_pred_classes)]

print("\n========== Classification Report ==========")
print(classification_report(y_true, y_pred_classes, target_names=class_labels))