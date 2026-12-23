# 👁️ AI-Based Diabetic Retinopathy Screening System

A deep learning-based web application that analyzes retinal fundus images and predicts the severity of Diabetic Retinopathy using a trained ResNet18 model.

The application also provides prediction confidence, screening recommendations, and patient record management through an interactive Streamlit interface.

## 🚀 Live Demo

🔗 **[Open Live Application](https://diabetic-retinopathy-project-wsmjfbh3dgmph6aszhxam7.streamlit.app/)**

## ✨ Features

- Upload retinal fundus images (JPG, JPEG, PNG).
- AI-based diabetic retinopathy classification.
- Prediction confidence score.
- Screening recommendations based on predicted results.
- Patient information management.
- SQLite database integration.
- Search and view patient history.
- Delete patient records.
- Interactive dashboard displaying patient statistics.
- User-friendly Streamlit interface.

## 🧠 Disease Classification

The model classifies retinal images into five categories:

| Class | Disease Stage |
|---|---|
| 0 | No Diabetic Retinopathy |
| 1 | Mild Diabetic Retinopathy |
| 2 | Moderate Diabetic Retinopathy |
| 3 | Severe Diabetic Retinopathy |
| 4 | Proliferative Diabetic Retinopathy |

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Backend programming |
| PyTorch | Deep learning framework |
| ResNet18 | Image classification model |
| Torchvision | Image preprocessing |
| Streamlit | Web application |
| SQLite | Patient record management |
| NumPy | Numerical operations |
| Pillow | Image processing |
| Jupyter Notebook | Data preprocessing and EDA |
| Git & GitHub | Version control |
| Streamlit Cloud | Deployment |

## ⚙️ How the Application Works

1. Enter patient information.
2. Upload a retinal fundus image.
3. Click on Analyze Retinal Image.
4. The uploaded image is resized and preprocessed.
5. The trained deep learning model analyzes the image.
6. The application displays the predicted disease stage and confidence score.
7. A screening recommendation is provided.
8. Save the patient record for future reference.

## 🗄️ Database Management

The application uses SQLite to store patient screening records.

**Patient information includes:**
- Patient ID
- Patient Name
- Age
- Examination Date
- Predicted Diagnosis
- Prediction Confidence

Users can search patient records, view screening history, and delete records.

## 📂 Project Structure

```text
diabetic-retinopathy-project/
│
├── app/
├── models/
├── src/
├── static/
├── templates/
│
├── app.py
├── requirements.txt
│
├── aptos-eye-preprocessing-in-diabetic-retinopathy-eda.ipynb
├── aptos-eye-preprocessing-in-diabetic-retinopathy.ipynb
│
└── README.md
```

## 💻 Run Locally

**Step 1: Clone the repository**

```bash
git clone https://github.com/Adarsh-Khatangale/diabetic-retinopathy-project.git
```

**Step 2: Navigate to the project**

```bash
cd diabetic-retinopathy-project
```

**Step 3: Install dependencies**

```bash
pip install -r requirements.txt
```

**Step 4: Run the application**

```bash
streamlit run app.py
```

**Step 5: Open in browser**

```text
http://localhost:8501
```

## 🎯 Project Objectives

- Apply deep learning to retinal image classification.
- Develop an AI-assisted diabetic retinopathy screening application.
- Integrate image processing and machine learning techniques.
- Implement patient record management using SQLite.
- Deploy a functional AI application on the cloud.

## 🔮 Future Enhancements

- Improve prediction performance through model optimization.
- Add explainable AI using Grad-CAM.
- Generate downloadable patient screening reports.
- Add voice-based assistance.
- Extend the application with additional healthcare features.

## ⚠️ Disclaimer

This application is developed for educational and research purposes. Its predictions are intended for screening support only and should not be considered a medical diagnosis. Consult a qualified ophthalmologist for professional evaluation.

## 👨‍💻 Author

**Adarsh Khatangale**

Computer Science Engineering

- GitHub: [Adarsh-Khatangale](https://github.com/Adarsh-Khatangale)
- Project Repository: [Diabetic Retinopathy Project](https://github.com/Adarsh-Khatangale/diabetic-retinopathy-project)
- Live Application: [Try Project](https://diabetic-retinopathy-project-wsmjfbh3dgmph6aszhxam7.streamlit.app/)

---

⭐ If you find this project useful, consider giving this repository a star!
