# SafePlant — clean rebuild

A Flask web application for experimental plant-leaf image classification. It uses a MobileNetV2 model trained on PlantVillage. It is an educational screening aid, **not a substitute for an agronomist or laboratory diagnosis**.

## Important before starting

- The ZIP contains the complete application source and training pipeline.
- It does **not** contain trained model weights or the dataset.
- The first training run downloads PlantVillage (about 828 MB) and pretrained ImageNet weights.
- Training 38 classes on a CPU can take hours. Google Colab with a GPU is recommended.
- PlantVillage images are largely controlled-background images; performance on real field photos may be lower.

## Windows setup (PowerShell)

### 1. Install Python

Install **Python 3.11 (64-bit)** from https://www.python.org/downloads/release/python-31111/
During installation, tick **Add Python to PATH**.

Open a NEW PowerShell window and check:

```powershell
py -3.11 --version
```

### 2. Extract this ZIP

Extract `SafePlant_Rebuild.zip` to:

`D:\SafePlant`

Then run:

```powershell
cd D:\SafePlant
```

### 3. Create the environment and install packages

```powershell
py -3.11 -m venv venv
.\venv\Scripts\python.exe -m pip install --upgrade pip
.\venv\Scripts\python.exe -m pip install -r requirements.txt
```

Do not activate the environment; use `.\venv\Scripts\python.exe` in every command.

### 4. Train the model

```powershell
.\venv\Scripts\python.exe train_model.py
```

This downloads PlantVillage and trains the classifier. Keep the computer connected to the internet and power. If training fails or the computer runs out of memory, stop and use the Google Colab route below.

### 5. Start SafePlant

```powershell
.\venv\Scripts\python.exe app.py
```

Open http://127.0.0.1:5000 in your browser. Upload a clear JPG, PNG, or WEBP leaf image.

## Recommended alternative: train in Google Colab

If your Windows computer does not have enough memory or training is too slow:
1. Open https://colab.research.google.com/
2. Create a new notebook and set Runtime → Change runtime type → T4 GPU (if available).
3. Upload this project's `train_model.py` and follow the project setup, or ask for the Colab notebook version before proceeding.
4. Download the generated `safeplant_model.keras` and `class_names.json`.
5. Put both files in this project's `models` folder.

## Dataset

This project uses the PlantVillage dataset via TensorFlow Datasets. It contains 54,303 images in 38 categories. Dataset documentation and citation:
https://www.tensorflow.org/datasets/catalog/plant_village

Original dataset paper: https://arxiv.org/abs/1511.08060

## Deploying

Do not deploy until local training and image prediction work. A trained `.keras` model must be available to the Render service. The model file is intentionally excluded from Git by `.gitignore`; for deployment, we will choose a reliable model-storage method and configure it deliberately. Do not commit credentials or private data.

## Troubleshooting

- `py -3.11` not found: reinstall Python 3.11 x64 and enable PATH, or open a new terminal.
- PowerShell activation blocked: no activation is required; use the explicit venv Python path shown above.
- `ModuleNotFoundError`: rerun the pip install command using `.\venv\Scripts\python.exe`.
- Model missing message in the web app: training has not completed or the two model files are not in `models/`.
- Low confidence: the app shows the top three classes, but predictions can be wrong. Take a clear, well-lit photo with one leaf in focus.

## Project layout

```text
SafePlant/
  app.py
  train_model.py
  requirements.txt
  .python-version
  models/
  templates/
    index.html
  static/
    style.css
  uploads/
  README.md
```
