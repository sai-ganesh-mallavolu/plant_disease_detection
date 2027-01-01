# 🌱 Plant Disease Detection with Explainable AI (Grad-CAM)

An end-to-end Deep Learning and Computer Vision web application that classifies **15 plant leaf disease classes** across Pepper, Potato, and Tomato using **MobileNetV2 Transfer Learning**, explains every prediction visually using **Grad-CAM**, and serves live predictions through a **Flask + ngrok** web interface.

---

## 📌 Project Overview

Early and accurate detection of plant diseases helps reduce crop loss. Rather than treating the neural network as a black box, this project pairs lightweight transfer learning (**MobileNetV2**) with **Explainable AI (Grad-CAM)** heatmaps so users can see the exact regions of a leaf that influenced the model's prediction.

---

## ✨ Key Features

* **15-Class Leaf Disease Classification** on the **PlantVillage** dataset (20,638 images).
* **Transfer Learning with MobileNetV2** pretrained on ImageNet (`224 × 224 × 3` input).
* **Regularization & Augmentation** (`RandomFlip`, `RandomRotation`, `RandomZoom`, `RandomTranslation`, `RandomContrast`, `Dropout`, `L2` regularization, and `EarlyStopping`).
* **Explainable AI (Grad-CAM)** generating `7 × 7` spatial activation heatmaps overlaid on the original leaf image.
* **Interactive Flask Web App** exposed via **ngrok** for uploading leaf images and viewing the predicted disease, confidence score, and Grad-CAM overlay in real time.

---

## 📊 Dataset Summary

* **Source:** PlantVillage Dataset (`plantdisease.zip`)
* **Total Images:** **20,638**
* **Classes:** **15** (Pepper Bell, Potato, and Tomato — healthy and diseased leaves)
* **Split:** 80% Training (`16,511` images) / 20% Validation (`4,127` images), `seed = 42`
* **Image Size:** `224 × 224 × 3`
* **Batch Size:** `32`

### Classes (0–14)

| ID | Class Name | ID | Class Name |
| :--- | :--- | :--- | :--- |
| 0 | `Pepper__bell___Bacterial_spot` | 8 | `Tomato_Leaf_Mold` |
| 1 | `Pepper__bell___healthy` | 9 | `Tomato_Septoria_leaf_spot` |
| 2 | `Potato___Early_blight` | 10 | `Tomato_Spider_mites_Two_spotted_spider_mite` |
| 3 | `Potato___Late_blight` | 11 | `Tomato__Target_Spot` |
| 4 | `Potato___healthy` | 12 | `Tomato__Tomato_YellowLeaf__Curl_Virus` |
| 5 | `Tomato_Bacterial_spot` | 13 | `Tomato__Tomato_mosaic_virus` |
| 6 | `Tomato_Early_blight` | 14 | `Tomato_healthy` |
| 7 | `Tomato_Late_blight` |  |  |

---

## 🧠 Model Architecture & Training

```text
Input Image (224 × 224 × 3)
        ↓
Data Augmentation (Flip, Rotation, Zoom, Translation, Contrast)
        ↓
MobileNetV2 Preprocessing
        ↓
MobileNetV2 Base (ImageNet weights, frozen)
        ↓
Global Average Pooling 2D
        ↓
Dropout (0.30)
        ↓
Dense (128 units, ReLU, L2 = 0.001)
        ↓
Dropout (0.20)
        ↓
Dense (15 units, Softmax)
```

* **Optimizer:** Adam (`learning_rate = 0.0001`)
* **Loss Function:** `sparse_categorical_crossentropy`
* **Callbacks:** `EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True)`
* **Epochs:** 10 (trained on Google Colab **T4 GPU**)
* **Saved Model:** `plant_disease_mobilenetv2.keras`

---

## 📈 Results & Evaluation

| Metric | Value |
| :--- | :--- |
| **Validation Accuracy** | **80.62%** (`0.8062`) |
| **Validation Loss** | **0.5722** |
| **Validation Samples** | **4,127** |

### Evaluation Outputs Included in the Notebook

* Training vs. Validation **Accuracy** and **Loss** curves
* Per-class **Classification Report** (`Precision`, `Recall`, `F1-score`)
* **Confusion Matrix** heatmap across all 15 classes
* Single-image inference + 3-panel **Grad-CAM** visualization (`Original` | `Heatmap` | `Overlay`)

---

## 🌐 Live Web App Demo (Flask + ngrok)

The notebook includes a background **Flask** server connected to a public **ngrok** URL:

1. Upload a leaf image (`JPG`, `JPEG`, or `PNG`).
2. View the **Predicted Class** and **Confidence Score (%)**.
3. Inspect the **Grad-CAM Explanation** heatmap overlaid on the uploaded leaf.

---

## 🚀 How to Run (Google Colab)

1. Open `Plant_Disease_Detection_XAI.ipynb` in **Google Colab** and select a **T4 GPU** runtime (`Runtime → Change runtime type → T4 GPU`).
2. Place `plantdisease.zip` in your Google Drive at:

   ```text
   /content/drive/MyDrive/DL/Project 1/plantdisease.zip
   ```
3. Run the notebook cells sequentially:
   * **Steps 1–10:** Mount Drive, extract dataset, inspect class distribution, apply data augmentation, and prefetch batches.
   * **Steps 11–17:** Build MobileNetV2 model, train for 10 epochs with Early Stopping, evaluate, and save `plant_disease_mobilenetv2.keras`.
   * **Steps 18–31:** Generate predictions, classification report, confusion matrix, and Grad-CAM visualizations.
   * **Steps 32–42:** Install `flask` and `pyngrok`, enter your ngrok authtoken when prompted, start the background Flask server on port `5000`, and open the generated public URL.

---

## 🛠️ Tech Stack

* **Language:** Python
* **Deep Learning:** TensorFlow, Keras, MobileNetV2
* **Explainable AI:** Grad-CAM (`tf.GradientTape`)
* **Computer Vision & Data:** OpenCV, Pillow (PIL), NumPy, Scikit-learn
* **Visualization:** Matplotlib, Seaborn
* **Web & Deployment:** Flask, HTML/CSS, pyngrok, Google Colab (T4 GPU)

---

## 📁 Project Structure

```text
├── Plant_Disease_Detection_XAI.ipynb   # Complete training, evaluation, Grad-CAM & Flask notebook
├── plant_disease_mobilenetv2.keras     # Saved trained model (generated after training)
└── README.md                           # Project documentation
```

---

## 👤 Author

**Mallavolu Sai Ganesh**

* GitHub: [sai-ganesh-mallavolu](https://github.com/sai-ganesh-mallavolu)
* Email: `mallavolusaiganesh@gmail.com`