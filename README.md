# 🌱 SafePlant AI — Plant Disease Detection

**An AI-powered plant leaf screening application built with Flask and TensorFlow.**

SafePlant AI uses a deep-learning image classification model based on MobileNetV2 to identify potential plant diseases from leaf photographs and display prediction results with confidence scores.

🔗 **Live Application:** https://safeplant.onrender.com/

---

## ✨ Features

- AI-powered plant leaf image classification.
- Supports 39 output classes.
- Displays the top three prediction results.
- Confidence scores for predictions.
- Image upload support: JPG, JPEG, PNG and WEBP.
- Lightweight Flask web interface.
- TensorFlow-based deep learning inference.
- Confidence-based uncertainty indication.

## 🧠 Model Information

| Attribute | Details |
|---|---|
| Architecture | MobileNetV2 |
| Framework | TensorFlow / Keras |
| Dataset | PlantVillage |
| Input image size | 160 × 160 |
| Output classes | 39 |
| Validation accuracy | Approximately 95.54% |
| Model format | `.keras` |

**Important:** The reported accuracy is from internal validation on PlantVillage data. It does not represent guaranteed accuracy on real-world field photographs. Backgrounds, lighting, image quality and unfamiliar plant conditions can affect predictions.

## 🛠️ Technology Stack

- **Programming:** Python
- **Machine Learning:** TensorFlow, Keras, NumPy
- **Backend:** Flask
- **Image Processing:** Pillow
- **Frontend:** HTML, CSS
- **Deployment:** Render
- **Version Control:** Git and GitHub

## 📂 Project Structure

```text
SafePlant/
│
├── app.py
├── train_model.py
├── requirements.txt
├── .python-version
├── README.md
│
├── models/
│   ├── safeplant_model.keras
│   └── class_names.json
│
├── templates/
│   └── index.html
│
├── static/
│   └── style.css
│
└── uploads/
```

## 🚀 Run Locally

### 1. Clone the repository

```bash
git clone https://github.com/avani-29-kits/SafePlant.git
cd SafePlant
```

### 2. Create a virtual environment

```bash
py -3.12 -m venv venv
```

### 3. Install dependencies

```bash
venv\Scripts\python.exe -m pip install --upgrade pip
venv\Scripts\python.exe -m pip install -r requirements.txt
```

### 4. Start the application

```bash
venv\Scripts\python.exe app.py
```

### 5. Open in your browser

http://127.0.0.1:5000/

Upload a clear plant leaf image to receive the model's predictions.

**Note:** The trained model files are included in the repository. You do not need to retrain the model just to run the application.

## 📊 Dataset

SafePlant AI was trained using the PlantVillage dataset, a publicly available collection of plant leaf images.

Dataset source:  
https://www.tensorflow.org/datasets/catalog/plant_village

Original research paper:  
https://arxiv.org/abs/1511.08060

## 🌐 Deployment

The application is deployed using Render.

**Live URL:** https://safeplant.onrender.com/

The deployed application loads its trained model and performs image inference through the Flask backend.

## ⚠️ Limitations

- Predictions are based on the classes represented in the training dataset.
- Real-world field conditions may reduce prediction reliability.
- Similar-looking diseases can be difficult to distinguish.
- Results should be treated as preliminary screening, not professional agricultural diagnosis.

**SafePlant AI is an educational screening tool, not a substitute for an agronomist or laboratory diagnosis.**

## 🔮 Future Improvements

- Expand training with real-world field images.
- Improve model generalization across lighting and backgrounds.
- Add plant-specific disease information and treatment guidance.
- Introduce prediction history and analytics.
- Explore mobile-friendly deployment.

## 🖥️ Application Screenshots

### SafePlant Homepage
![SafePlant Homepage](screenshots/homepage.png)

### Plant Disease Prediction
![SafePlant Prediction](screenshots/prediction-result.png)

## 👩‍💻 Developer

**Avani Mitra**

Computer Science Engineering | AI & Machine Learning

GitHub: https://github.com/avani-29-kits

---

*Built to explore the practical application of deep learning in agriculture.* 🌱
