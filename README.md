## 🇹🇷 TSLFormer: A Lightweight Transformer Model for Turkish Sign Language (TSL) Recognition via Skeletal Landmarks

This repository presents **TSLFormer**, a light and robust model for word-level Turkish Sign Language (TSL) recognition. The project innovates by treating TSL gestures as ordered, string-like language sequences and employing a **Transformer** architecture for efficient sequence-to-sequence recognition.

A core feature is the reliance on **3D skeletal landmark positions**—extracted via **Google's MediaPipe**—instead of computationally expensive raw video. This approach drastically reduces input dimensionality while retaining the crucial semantic and temporal information of the signs.

---

### 🧠 Methodology and TSLFormer Architecture

The TSLFormer workflow consists of three main stages: feature extraction, sequence modeling, and prediction:

#### 1. Feature Extraction (`mediapipe-feature-extraction.ipynb`)
* **Tool:** Utilizes **Google MediaPipe** to robustly detect and track 3D coordinates for all relevant skeletal joints (Hand and Pose landmarks).
* **Data Prep:** The script processes raw video from the AUTSL dataset, extracts features frame-by-frame, and uses **interpolation** to handle missing landmark data, resulting in clean, ready-to-use landmark CSV files (e.g., the `MediaPipe Marked AUTSL` dataset).

#### 2. TSLFormer Model (`eos-transformer (2).ipynb` & `framesamplingpredfinal.py`)
* **Architecture:** The model is a **Transformer Encoder**-based network. It is designed to capture complex temporal dependencies within the skeletal joint sequences.
* **Components:**
    * **Custom Positional Encoding:** Dynamically calculates positional encodings to inject sequence order information into the input embeddings.
    * **Lightweight Design:** Optimized number of layers and heads to ensure quick training and fast inference, distinguishing it from general-purpose, heavy Transformer models.
* **Training:** Implemented in PyTorch, the model is trained using **Stratified K-Fold Cross-Validation** to ensure robust performance across different subsets of the data.

#### 3. Prediction and Demo (`framesamplingpredfinal.py`)
* This Python script serves as the **final demonstration and inference pipeline** for the trained TSLFormer model.
* It loads the trained weights and the necessary sequence preprocessing logic.
* **Output:** The script showcases a live prediction of the TSL word, providing the **Top 5 predicted classes** along with their confidence probabilities.

---

### 📊 Key Results

TSLFormer achieved highly competitive results on the Turkish Sign Language datasets, demonstrating the effectiveness of the landmark-based Transformer approach:

* **Metric 1:** *[Include the primary accuracy metric from the paper if available, e.g., Top-1 Accuracy: 85.5%]*
* **Metric 2:** *[Include the secondary metric, e.g., F1 Score: 84.9%]*
* The model size and computational demands are significantly lower than traditional CNN/RNN approaches working on raw video.

---

### 📁 Repository Contents

| File | Primary Purpose | Key Technology/Functionality |
| :--- | :--- | :--- |
| `TSLFormer__A_Lightweight_Transformer_Model...pdf` | **Project Documentation/Paper** | Detailed model, methodology, and experimental results. |
| `mediapipe-feature-extraction.ipynb` | **Feature Engineering** | Video processing, MediaPipe landmark extraction (Pose/Hand), and data cleaning/interpolation. |
| `eos-transformer (2).ipynb` | **Model Training & Evaluation** | Full PyTorch implementation of the TSLFormer architecture and K-Fold cross-validation training. |
| `framesamplingpredfinal.py` | **Inference Demo** | Definition of the final `SignLanguageTransformer` class, **Top 5 prediction logic**, and model demonstration. |

---

### 🔗 Datasets

The project relies on two core Kaggle datasets for data integrity and feature extraction:

| Dataset Name | Kaggle Link | Role in Project |
| :--- | :--- | :--- |
| **MediaPipe Marked AUTSL** | [Link](https://www.kaggle.com/datasets/kutayertrk/mediapipe-marked-autsl) | **Pre-processed Input.** Contains the ready-to-use 3D skeletal landmark features extracted from the videos. **Used directly for TSLFormer training.** |
| **AUTSL** | [Link](https://www.kaggle.com/datasets/sttaseen/autsl) | **Raw Video Source.** The original dataset containing the TSL videos. Used as the input source for the MediaPipe feature extraction script. |

---

### 👨‍💻 Authors

This research was conducted by:

* **Kutay ERTÜRK**
* **İrem SARIALTIN**
* **Furkan ALTINIŞIK**
* **Prof. Ömer Nezih GEREK**

*(Eskişehir Technical University, Department of Electrical and Electronics Engineering)*