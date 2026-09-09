# MedSkinAI-Milestone---1
MedSkin AI – Skin Disease Classification Project Documentation
1. Project Overview
MedSkin AI is a deep learning–based system for multi-class skin disease classification from images. It uses transfer learning with the MobileNetV2 convolutional neural network, fine-tuned on a public skin disease image dataset, to predict the most likely disease category for a given skin image.

The project demonstrates:

Data loading and preprocessing for image classification

Transfer learning with a pretrained ImageNet backbone (MobileNetV2)

Model training, validation, and evaluation

Visualization of training curves and confusion matrix

Saving the trained model

Inference on user-uploaded images

2. Dataset
Source:
Kaggle dataset: “Skin Disease Dataset” by pacificrm
URL: 
https://www.kaggle.com/datasets/pacificrm/skindiseasedataset

Structure (as used in the code):

Root: SkinDisease/SkinDisease/

train/ – training images, organized in subfolders by class

test/ – test images, organized in subfolders by class

The dataset contains images labeled into multiple skin disease categories (e.g., acne, eczema, psoriasis, vitiligo, skin cancer, etc.). The exact number of classes is determined at runtime via train_data.num_classes or len(classes).

The code uses ImageDataGenerator with:

Pixel rescaling: 1./255

Optional validation_split=0.2 on the training folder to create train/validation splits

target_size=(224, 224) to match MobileNetV2 input

batch_size=32

class_mode="categorical" for one-hot encoded labels

3. Model Architecture
The model is built using Keras (TensorFlow) with MobileNetV2 as the base.

3.1 Base Model
python
base_model = MobileNetV2(
    input_shape=(224, 224, 3),
    include_top=False,
    weights="imagenet"
)
Pretrained on ImageNet

Top classification layers removed (include_top=False)

Input shape: (224, 224, 3)

Two training strategies are shown in the code:

Feature extractor (frozen base):

python
base_model.trainable = False
Fine-tuning (partial unfreezing):

python
for layer in base_model.layers[:-30]:
    layer.trainable = False
for layer in base_model.layers[-30:]:
    layer.trainable = True
This keeps early layers frozen and fine-tunes the last 30 layers.

3.2 Custom Head
On top of the base model, the following layers are added:

python
x = base_model.output
x = GlobalAveragePooling2D()(x)
x = BatchNormalization()(x)
x = Dense(256, activation="relu")(x)
x = Dropout(0.5)(x)
output = Dense(NUM_CLASSES, activation="softmax")(x)
GlobalAveragePooling2D: reduces spatial dimensions to a feature vector

BatchNormalization: stabilizes training

Dense(256, relu): learned feature representation

Dropout(0.5): regularization to reduce overfitting

Dense(NUM_CLASSES, softmax): final multi-class classification layer

Full model:

python
model = Model(inputs=base_model.input, outputs=output)
4. Training Configuration
Optimizer:

python
optimizer = tf.keras.optimizers.Adam(learning_rate=1e-4)  # or 0.001 in earlier runs
Loss:

python
loss = "categorical_crossentropy"
Metrics:

python
metrics = ["accuracy"]
Compilation:

python
model.compile(
    optimizer=optimizer,
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)
Training:

python
EPOCHS = 10  # or 15 in fine-tuning stage
history = model.fit(
    train_data,
    validation_data=val_data,
    epochs=EPOCHS
)
train_data: training generator

val_data: validation generator (20% split from training folder)

5. Evaluation
5.1 Test Set Evaluation
python
y_true = test_data.classes
y_pred_probs = model.predict(test_data)
y_pred = np.argmax(y_pred_probs, axis=1)

acc = accuracy_score(y_true, y_pred)
print("Test Accuracy:", acc * 100, "%")

class_labels = list(test_data.class_indices.keys())
print("\nClassification Report:\n")
print(classification_report(y_true, y_pred, target_names=class_labels))
Uses test_data generator with shuffle=False

Computes overall accuracy and per-class precision, recall, F1-score via classification_report

5.2 Confusion Matrix
python
cm = confusion_matrix(y_true, y_pred)

plt.figure(figsize=(8, 6))
sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=class_labels,
    yticklabels=class_labels
)
plt.xlabel("Predicted Label")
plt.ylabel("True Label")
plt.title("Confusion Matrix")
plt.show()
Visualizes misclassifications across disease categories.

6. Training Visualization
Two plots are generated from history:

Accuracy vs Epochs

python
plt.plot(history.history['accuracy'], label='Training Accuracy')
plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
plt.title('Training vs Validation Accuracy')
plt.xlabel('Epochs')
plt.ylabel('Accuracy')
plt.legend()
plt.show()
Loss vs Epochs

python
plt.plot(history.history['loss'], label='Training Loss')
plt.plot(history.history['val_loss'], label='Validation Loss')
plt.title('Training vs Validation Loss')
plt.xlabel('Epochs')
plt.ylabel('Loss')
plt.legend()
plt.show()
These help diagnose overfitting/underfitting and choose appropriate epochs.

7. Model Saving
The trained model is saved in two formats:

python
model.save("skin_disease_model.h5")
model.save("skin_disease_model.keras")
print("Model saved successfully!")
.h5: legacy Keras format

.keras: newer Keras format

These files can be reloaded later for inference or deployment.

8. Inference on New Images
The project includes code to classify a user-uploaded image (e.g., in Google Colab):

python
from google.colab import files
uploaded = files.upload()

img_path = list(uploaded.keys())[0]

img = image.load_img(img_path, target_size=(224, 224))
img_array = image.img_to_array(img)
img_array = img_array / 255.0
img_array = np.expand_dims(img_array, axis=0)

prediction = model.predict(img_array)
predicted_class = np.argmax(prediction, axis=1)[0]

class_labels = list(train_data.class_indices.keys())
print("Predicted Class:", class_labels[predicted_class])
Steps:

Upload image via Colab file uploader

Load and resize to (224, 224)

Normalize pixel values to [0, 1]

Add batch dimension

Run model.predict

Convert predicted index to class label

9. Project Files and Workflow Summary
Key components in the notebook/script:

Dataset download:

python
import kagglehub
dataset_path = kagglehub.dataset_download("pacificrm/skindiseasedataset")
Data generators:

train_data, val_data, test_data via ImageDataGenerator and flow_from_directory

Model definition:

MobileNetV2 base + custom classification head

Training:

model.fit with train and validation generators

Evaluation:

Accuracy, classification report, confusion matrix on test set

Visualization:

Training/validation accuracy and loss curves

Confusion matrix heatmap

Model persistence:

Save .h5 and .keras files

Inference demo:

Upload image → preprocess → predict → print class

10. Dependencies
Typical environment (e.g., Google Colab) includes:

tensorflow / tf.keras

numpy

matplotlib

seaborn

scikit-learn

kagglehub (for dataset download in Colab)

Installation (if needed):

bash
pip install tensorflow numpy matplotlib seaborn scikit-learn kagglehub
11. Usage Notes and Possible Improvements
Ensure directory structure matches what flow_from_directory expects (<root>/<class_name>/<images>).

Consider data augmentation (rotation, flips, zoom, etc.) in ImageDataGenerator to improve generalization.

For production, wrap inference in a simple API (e.g., FastAPI/Flask) and serve the saved model.

Monitor class imbalance; consider class weights or focal loss if some diseases are underrepresented.
