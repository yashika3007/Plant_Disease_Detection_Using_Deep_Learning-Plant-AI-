# 🌿 PlantAI – Plant Disease Detection Using Deep Learning

## 📌 Project Overview

PlantAI is a Deep Learning-based web application developed to identify plant diseases through leaf image analysis. The system uses the MobileNetV2 Convolutional Neural Network (CNN) architecture to classify plant leaf images into different disease categories and generate predictions.

The website provides a user-friendly interface where users can upload plant leaf images and receive disease predictions. It also includes user authentication, prediction history, and an admin dashboard for managing users and monitoring system activities.

The primary goal of PlantAI is to make plant disease identification more accessible through deep learning technology and support early identification of potential plant health issues.

The model was evaluated on the PlantVillage validation dataset containing 10,861 images across 38 classes, achieving 94.43% validation accuracy.

## 🖥️ Application Homepage

<p align="center">
  <img src="screenshots/Homepage.png" width="850" alt="PlantAI Homepage">
</p>

## 🎯 Objectives

- Detect plant diseases using deep learning.
- Help identify plant diseases at an early stage.
- Provide an easy-to-use web interface for farmers and users.
- Maintain prediction history for registered users.

## ✨ Key Features

- User Registration and Login
- Admin Login and Dashboard
- Plant Leaf Image Upload
- Deep Learning-Based Disease Prediction
- MobileNetV2 Model Integration
- Prediction History
- Disease Classification Results
- Admin User Management
- Responsive Web Interface

## 🛠️ Technologies Used

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Deep Learning | TensorFlow, Keras |
| Model Architecture | MobileNetV2 |
| Backend | Flask |
| Database | SQLite |
| Frontend | HTML, CSS, JavaScript |
| Dataset | PlantVillage |

## 🧠 Model Performance

The MobileNetV2 model was evaluated on a validation dataset containing 10,861 images across 38 classes.

| Evaluation Metric | Score |
|---|---:|
| Validation Accuracy | 94.43% |
| Weighted Precision | 94.62% |
| Weighted Recall | 94.43% |
| Weighted F1-Score | 94.35% |

**Note:** These are validation results, not independent test-set results. Further testing on real-world field images is required.

## 📂 Project Structure

```text
Plant-Disease-Detection/
│
├── model/
│   ├── plant_disease_model_mobilenet.keras
│   └── class_names_mobilenet.json
│
├── results/
│   ├── accuracy_graph.png
│   ├── loss_graph.png
│   ├── confusion_matrix.png
│   └── classification_report.txt
│
├── static/
├── templates/
│
├── app.py
├── init_db.py
├── create_admin.py
├── train_model.py
├── train_model_improved.py
├── evaluate_model.py
├── requirements.txt
└── README.md
```

## ⚙️ Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/yashika3007/Plant_Disease_Detection_Using_Deep_Learning-Plant-AI-.git
```

### 2. Navigate to the Project Directory

```bash
cd Plant_Disease_Detection_Using_Deep_Learning-Plant-AI-
```

### 3. Create a Virtual Environment

```bash
python -m venv venv
```

### 4. Activate Virtual Environment

Windows:

```bash
venv\Scripts\activate
```

### 5. Install Dependencies

```bash
pip install -r requirements.txt
```

### 6. Initialize Database

```bash
python init_db.py
```

### 7. Run the Application

```bash
python app.py
```

Open the application in your browser at:

```text
http://127.0.0.1:5000/
```

## 🔄 How It Works

1. User opens the PlantAI web application.
2. User uploads a plant leaf image.
3. The image is processed and resized for model input.
4. The MobileNetV2 model analyzes the image.
5. The model predicts the plant disease class.
6. The prediction result is displayed to the user.
7. Prediction history can be maintained for logged-in users.

## 📊 Project Results

The project includes model evaluation outputs such as:

- Accuracy Graph
- Loss Graph
- Confusion Matrix
- Classification Report
- Model Metrics

## 🚀 Future Improvements

- Test the model using real-world field images.
- Improve prediction accuracy across different environmental conditions.
- Add more plant disease categories.
- Deploy the application on a cloud platform.
- Improve the user experience and accessibility.

## 👩‍💻 Developer

- **Yashika Jha**
- **Anuj Sharma**

GitHub: https://github.com/yashika3007

---

⭐ If you find this project useful, consider giving the repository a star!
