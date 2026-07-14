# 🧠 Medical Diagnostics Platform: Brain Tumor & Alzheimer's Detection System

[![Python Version](https://img.shields.io/badge/Python-3.8%20%7C%203.9%20%7C%203.10-blue.svg)](https://www.python.org/)
[![Framework](https://img.shields.io/badge/Flask-2.x-lightgrey.svg?style=flat&logo=flask&logoColor=white)](https://flask.palletsprojects.com/)
[![Deep Learning](https://img.shields.io/badge/TensorFlow-2.x-orange.svg?style=flat&logo=tensorflow&logoColor=white)](https://www.tensorflow.org/)
[![Computer Vision](https://img.shields.io/badge/OpenCV-4.x-white.svg?style=flat&logo=opencv&logoColor=white)](https://opencv.org/)
[![Database](https://img.shields.io/badge/SQLite-3-003B57.svg?style=flat&logo=sqlite&logoColor=white)](https://www.sqlite.org/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](https://opensource.org/licenses/MIT)

A comprehensive, interactive web-based telemedicine platform that integrates fine-tuned Deep Learning (EfficientNetB0) models to diagnose Brain Tumors and classify Alzheimer's Disease stages from medical MRI scans. The application provides dedicated portals for patients (Users), clinical specialists (Specialists/Doctors), and system administrators, enabling real-time consultation chats, diagnostic reporting, and subscription plan management.

---

## 🌟 Key Features

### 1. Advanced Diagnostic AI Models
*   **Brain Tumor Detection**: Uses a fine-tuned **EfficientNetB0** model (`b_tumor_model.h5`) to analyze MRI scans and classify them into four categories:
    *   `Glioma`
    *   `Meningioma`
    *   `Pituitary`
    *   `No Tumor`
*   **Alzheimer's Stage Classification**: Employs a dedicated **EfficientNetB0** classification model (`alzheimer_model.h5`) trained on clinical imaging data to classify cognitive levels into:
    *   `Non-Demented` (Healthy)
    *   `Very Mild Demented`
    *   `Mild Demented`
    *   `Moderate Demented`
*   **Computer Vision Pre-processing**: Uses **OpenCV** for image resizing, color conversions (RGB/HSV), and mask tracking filter configurations.

### 2. Multi-Role Workflows & Portals
*   **Patients (Users)**: 
    *   Register, manage subscription plans (Half-Yearly or Yearly).
    *   Submit scans for diagnostics.
    *   Real-time chat consults with verified doctors/specialists.
    *   Update credit card and billing details.
*   **Specialists (Doctors/Clinical Admins)**:
    *   Register with credentials and an upload of a diagnostic MRI scan (which automatically runs AI model analysis to determine diagnostic specialization or validation).
    *   Wait for verification from the System Administrator.
    *   Access patient chats, medical reports, and AI diagnostic results.
*   **System Administrators (Admin)**:
    *   Review, approve, or reject pending specialist registrations.
    *   Configure subscription pricing rates (Half-Yearly and Yearly values).
    *   Monitor the database of registered users and specialists.

### 3. Interactive Communication & Billing
*   **Real-time Dynamic Chat**: A messaging terminal enabling patients and specialists to communicate.
*   **Access-Control & Subscriptions**: Restricted portal access based on subscription validity (days remaining checked during login).

---

## 📂 Project Structure

```text
├── Backend/
│   ├── app.py                   # Main Flask backend application (routes, models, DB context)
│   ├── b_tumor_model.h5         # Trained Brain Tumor classification model (~32MB)
│   ├── alzheimer_model.h5       # Trained Alzheimer's classification model (~41MB)
│   ├── db.sqlite3               # SQLite database containing user info, credentials, and chats
│   ├── requirement.txt          # Python dependencies list
│   ├── run_server.bat           # Windows double-click startup batch script
│   ├── train_bt.py              # Script to fine-tune EfficientNetB0 on Brain Tumor scans
│   ├── train_alz.py             # Script to fine-tune EfficientNetB0 on Alzheimer's dataset
│   ├── fix_models.py            # Helper utility to resolve Keras model loading issues
│   ├── test_models.py           # Integrity tests for verifying TensorFlow model predictions
│   └── media/                   # User upload directory for medical scans and profile assets
├── Frontend/
│   ├── templates/               # Jinja2 HTML layout pages (portals, logins, admin console)
│   └── static/                  # Static assets (custom styling sheets, logos, images)
└── Document/
    └── Brain Tumor and Alzheimer's detection.docx  # Project design documentation
```

---

## 🛠️ Technical Stack

*   **Backend**: Flask (Python)
*   **Database**: SQLite managed via Flask-SQLAlchemy (ORM)
*   **Deep Learning**: TensorFlow, Keras, NumPy
*   **Image Processing**: OpenCV (cv2), Pillow (PIL)
*   **Frontend**: HTML5, Vanilla CSS, Bootstrap

---

## 🚀 Installation & Setup

### Option A: Quick Start (Windows)
We provide a batch file that automatically activates your environment, installs dependencies, and runs the application:
1. Navigate to the `Backend` directory.
2. Double-click on `run_server.bat` (or execute it via CMD).
3. The server will start running on [http://127.0.0.1:8000/](http://127.0.0.1:8000/).

---

### Option B: Manual Setup (Cross-Platform)

#### 1. Clone the Repository
```bash
git clone https://github.com/Prajyot3/Brain-tumor-and-alzheimer.git
cd Brain-tumor-and-alzheimer
```

#### 2. Create and Activate a Virtual Environment
*   **Windows**:
    ```bash
    python -m venv .venv
    .venv\Scripts\activate
    ```
*   **macOS / Linux**:
    ```bash
    python3 -m venv .venv
    source .venv/bin/activate
    ```

#### 3. Install Dependencies
```bash
pip install -r Backend/requirement.txt
```
*Note: If encountering dependency resolution issues, you can install the core packages directly:*
```bash
pip install Flask Flask-SQLAlchemy opencv-python Pillow tensorflow numpy
```

#### 4. Run the Flask Server
```bash
cd Backend
python app.py
```
Open your browser and navigate to `http://127.0.0.1:8000/`.

---

## 🧠 Deep Learning Models & Training Details

Both diagnostic classifiers utilize the state-of-the-art **EfficientNetB0** architecture, pre-trained on ImageNet.

### Brain Tumor Model Fine-tuning (`train_bt.py`)
*   **Base Model**: `EfficientNetB0` (weights frozen except for the top 20 layers for fine-tuning).
*   **Data Augmentation**: `ImageDataGenerator` configured with a rotation range of 10°, zoom range of 0.1, and horizontal flip.
*   **Classifier Head**: Global Average Pooling 2D $\rightarrow$ Batch Normalization $\rightarrow$ Dense (256, ReLU) $\rightarrow$ Dropout (40%) $\rightarrow$ Dense (4, Softmax).
*   **Optimization**: Adam Optimizer (Learning Rate = $1\times10^{-4}$), Categorical Crossentropy Loss.
*   **Early Stopping**: Configured to halt training when validation accuracy reaches $\ge 95\%$.

### Alzheimer's Disease Stage Classifier (`train_alz.py`)
*   **Base Model**: `EfficientNetB0` (weights frozen except for the top 40 layers for fine-tuning).
*   **Data Augmentation**: Rotation range of 15°, zoom range of 0.15, horizontal flip, and 20% validation split.
*   **Classifier Head**: Global Average Pooling 2D $\rightarrow$ Batch Normalization $\rightarrow$ Dense (512, ReLU) $\rightarrow$ Dropout (50%) $\rightarrow$ Dense (4, Softmax).
*   **Optimization**: Adam Optimizer (Learning Rate = $1\times10^{-4}$).
*   **Early Stopping**: Training stops when validation accuracy reaches $\ge 90\%$.

---

## 🗺️ Application Routes Reference

| URL Path | HTTP Methods | Description |
|---|---|---|
| `/` | `GET` | Home screen / Landing Page |
| `/about/` | `GET` | Platform details, clinical team info, and objectives |
| `/Register/` | `GET`, `POST` | Patient (User) sign-up form with mock credit card details |
| `/User_login/` | `GET`, `POST` | Patient login portal (verifies active subscription validity) |
| `/StylishRegister/` | `GET`, `POST` | Specialist registration integrated with Brain Tumor scan upload & AI prediction |
| `/StylishRegister_blue/` | `GET`, `POST` | Specialist registration integrated with Alzheimer's scan upload & AI prediction |
| `/StylishRegister_green/` | `GET`, `POST` | Specialist registration integrated with OpenCV green color mask tracking |
| `/Stylish_login/` | `GET`, `POST` | Specialist login portal (accessible post-Admin confirmation status) |
| `/Admin_login/` | `GET`, `POST` | System administrator access dashboard |
| `/ViewUsers/` | `GET`, `POST` | Admin list of all registered patients |
| `/AcceptStylish/` | `GET`, `POST` | Admin screen to approve/confirm pending specialists |
| `/ManageSubscription/` | `GET`, `POST` | Admin panel to configure half-yearly and yearly subscription costs |
| `/User_Chat/` | `GET`, `POST` | Telehealth consultation hub (Patient-side) |
| `/Stylish_Chat/` | `GET`, `POST` | Telehealth consultation hub (Specialist-side) |
| `/MyDetails/` | `GET`, `POST` | Patient account details, credit card, and subscription billing details |
| `/UpdateSubscription/` | `POST` | Renews subscription packages using card credentials |

---

## 🔒 License & Contributions

1.  **Contributions**: Pull requests are welcome. For major changes, please open an issue first to discuss what you would like to change.
2.  **License**: Distributed under the MIT License. See `LICENSE` for more information.
