# 🌿 Plant Disease Detection Using Deep Learning

## 📌 Project Overview

Plant Disease Detection is a deep learning-based project that identifies plant diseases by analyzing images of plant leaves.

The system uses **MobileNet and TensorFlow** to classify leaf images into different plant disease categories. Image processing techniques are applied to prepare images before they are passed to the trained model for prediction.

The main objective is to support early identification of plant diseases and help farmers make informed decisions about crop health.

## 🎯 Project Objectives

- Detect plant diseases from leaf images using deep learning.
- Classify healthy and diseased plant leaves.
- Apply image preprocessing techniques to improve model input quality.
- Use transfer learning with MobileNet for image classification.
- Support early disease identification in agriculture.

## ✨ Key Features

- **Image Classification:** Identifies plant diseases from leaf images.
- **MobileNet Architecture:** Uses a lightweight deep learning architecture.
- **Image Preprocessing:** Resizes images and prepares them for model prediction.
- **Multiple Disease Classes:** Classifies images based on the trained dataset categories.
- **Model Training:** Supports training and validation using labelled image datasets.
- **Prediction:** Uses a trained model to classify new leaf images.

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Programming language |
| TensorFlow | Deep learning framework |
| Keras | Model development |
| MobileNet | Transfer learning architecture |
| NumPy | Numerical operations |
| OpenCV | Image processing |
| Matplotlib | Data visualization |
| Scikit-learn | Model evaluation |
| VS Code | Development environment |

## 🧠 Model Architecture

The project uses **MobileNet**, a lightweight convolutional neural network architecture suitable for image classification.

The workflow includes:

1. Load the plant leaf image dataset.
2. Preprocess images and resize them to 224 × 224 pixels.
3. Prepare training and validation datasets.
4. Apply MobileNet-based transfer learning.
5. Train the model using TensorFlow and Keras.
6. Evaluate model performance using validation data.
7. Use the trained model to predict plant disease categories.

## 📂 Dataset

The project uses a labelled plant leaf image dataset organized into training and validation folders.

Dataset structure:

```text
dataset/
├── train/
│   ├── Tomato___Early_blight/
│   ├── Tomato___healthy/
│   └── ...
│
└── valid/
    ├── Tomato___Early_blight/
    ├── Tomato___healthy/
    └── ...
```

Each folder represents a different plant disease or healthy category.

Note: The dataset is not necessarily included in this repository. Use your original dataset directory when training the model.

## ⚙️ Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/yuvanshankar36/Plant-disease-detection-from-leaf-images.git
```

### 2. Navigate to the project folder

```bash
cd Plant-disease-detection-from-leaf-images
```

### 3. Create a virtual environment

```bash
python -m venv venv
```

### 4. Activate the environment

Windows:

```bash
venv\Scripts\activate
```

### 5. Install dependencies

```bash
pip install tensorflow numpy opencv-python matplotlib scikit-learn pillow
```

Install any additional dependencies required by the application.

## 🚀 Model Training and Prediction

The general model workflow is:

1. Prepare the training and validation datasets.
2. Load and preprocess the images.
3. Initialize the MobileNet architecture.
4. Train the model using TensorFlow.
5. Evaluate the trained model.
6. Save the trained model.
7. Load the model for new image predictions.

Use the training and prediction scripts available in the project directory to execute these steps.

## 📊 Applications

- Agricultural disease identification.
- Early crop disease detection.
- Plant health monitoring.
- AI-assisted agricultural solutions.
- Computer vision research and development.

## 🔮 Future Improvements

- Add support for more plant species and disease categories.
- Improve model generalization using additional datasets.
- Develop a user-friendly web application.
- Provide disease prevention and treatment information.
- Deploy the model as an online agricultural assistance tool.
- Optimize the model for mobile devices.

## 👨‍💻 Developer

**Yuvan Shankar**

MCA Student | Aspiring AI/ML Engineer

- GitHub: https://github.com/yuvanshankar36
- LinkedIn: https://www.linkedin.com/in/yuvan-shankar-v-754403296/

---

⭐ If you find this project useful, consider giving the repository a star!
