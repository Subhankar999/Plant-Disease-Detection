
# 🌿 Plant Disease Prediction

A web app that detects plant leaf diseases from a photo. Upload a leaf image and the model tells you whether the plant is healthy or which disease it most likely has, along with a confidence score.

Built with **PyTorch** and **Streamlit**.

**Live demo:** _add your Streamlit Cloud link here_

![App screenshot](screenshot.png)

## Features

- **Single file mode:** upload one leaf image and get the result with a confidence gauge
- **Batch mode:** upload several images at once and download the results as a CSV
- **38 classes** across 14 crops: apple, blueberry, cherry, corn, grape, orange, peach, bell pepper, potato, raspberry, soybean, squash, strawberry and tomato
- Low-confidence warning and the next most likely predictions
- Runs on CPU, so no GPU is needed

## Project structure

```
├── streamlit_app.py          # Streamlit frontend + model inference
├── plant_disease_model.pth   # Trained model weights
├── class_names.json          # Class labels
├── requirements.txt          # Python dependencies
└── README.md
```

## Model

- Custom AlexNet-style CNN (3 convolutional layers and a 3-layer classifier head)
- Input: RGB image resized to 150 × 150, normalized with ImageNet mean and std
- Output: softmax probabilities over 38 classes
- Class names follow the PlantVillage naming format (`Crop___Condition`)

## Run locally

1. Clone the repository

   ```bash
   git clone https://github.com/<your-username>/<your-repo>.git
   cd <your-repo>
   ```

2. (Optional) Create a virtual environment

   ```bash
   python -m venv venv
   source venv/bin/activate      # Windows: venv\Scripts\activate
   ```

3. Install dependencies

   ```bash
   pip install -r requirements.txt
   ```

4. Start the app

   ```bash
   streamlit run streamlit_app.py
   ```

   The app opens at http://localhost:8501.



## How to use

1. Choose **Single File** or **Batch File**.
2. Drag and drop your leaf image(s), or click **Browse files**.
3. Click **Submit**.
4. Read the prediction and the confidence meter.

**Tips for best results:** use a clear, well-lit, close-up photo of a single leaf on a plain or uncluttered background. Supported formats are JPG, PNG, WEBP, BMP and TIFF.

## Limitations

- The model only recognizes the 38 classes it was trained on. Other plants or diseases will be misclassified.
- Photos with busy backgrounds, several leaves or poor lighting can reduce accuracy.
- Results are guidance only and not a substitute for advice from an agronomist or plant pathologist.

## Tech stack

Python · PyTorch · torchvision · Streamlit · Pillow · pandas ·Fast API

