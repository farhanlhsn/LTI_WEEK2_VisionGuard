# 👷🏗️ VisionGuard - Smart PPE Compliance Detector

<div align="center">

![Python](https://img.shields.io/badge/Python-3.7+-3776AB?style=for-the-badge&logo=python&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-4.x-5C3EE8?style=for-the-badge&logo=opencv&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-1.19+-013243?style=for-the-badge&logo=numpy&logoColor=white)

**Automatic PPE Compliance Detection for Construction Sites**  
*Focusing on Safety Goggles using Haar Cascades and Canny Edge Detection*

</div>

---

## 📋 Overview

**VisionGuard** is an intelligent computer vision system designed to automatically detect and verify the use of **safety goggles** on construction sites. Using advanced image processing techniques, VisionGuard distinguishes between safety goggles and regular glasses, helping ensure PPE compliance and workplace safety.

---

## ✨ Features

### 🔎 Detection Capabilities

| Feature | Description |
|---------|-------------|
| **Face Detection** | Detects human faces using Haar Cascade with CLAHE preprocessing |
| **Eye Detection** | Identifies eyes with adaptive ROI and predictive algorithms |
| **Goggles Classification** | Distinguishes safety goggles from regular glasses using edge density, contour analysis, and color metrics |
| **Dual Input Mode** | Supports both real-time webcam and static image analysis |

### 🧮 Advanced Heuristics

- **Adaptive ROI Calculation** - Dynamically adjusts region of interest based on eye positions
- **Geometric Validation** - Validates eye pair geometry using facial anatomy ratios
- **Edge Density Analysis** - Detects thick frames characteristic of safety goggles
- **Color Profile Analysis** - Identifies transparent lenses and dark frames
- **Contour Quality Assessment** - Evaluates shape and continuity of detected frames

### 🎨 Visual Indicators

- 🟢 **Green Box** - Safety goggles detected ✓
- 🟡 **Yellow Box** - Regular glasses detected
- 🔴 **Red Box** - No goggles detected ✗

---
## Demo 
![Terminal](assets/terminal.png)
![Goggles](assets/goggles.jpeg)
![Regular](assets/regular.jpeg)
![No Goggles](assets/nogoggles.jpeg)
---
## 📦 Installation

### Prerequisites

- Python 3.7 or higher
- pip package manager
- Webcam (for real-time detection mode)

### Step 1: Clone Repository

```bash
git clone https://github.com/farhanlhsn/LTI_WEEK2_VisionGuard.git
cd LTI_WEEK2_VisionGuard
```

### Step 2: Install Dependencies

```bash
pip install opencv-python-contrib numpy
```

### Step 3: Verify Installation

```bash
python main.py
```

---

## 🚀 Usage

### Interactive Menu

Run the main script to see the interactive menu:

```bash
python main.py
```

You'll be presented with options:

```
==================================================
VisionGuard - Safety Goggles Detection System
==================================================
1. Webcam Mode
2. Image Mode
4. Exit

Pilih mode [1-4]:
```

### Mode 1: Webcam Mode

Real-time detection using your webcam feed.

```bash
# Select option 1
# Press 'ESC' to exit
```

**Controls:**
- `ESC` - Exit the application

### Mode 2: Image Mode

Analyze a static image for safety goggles.

```bash
# Select option 2
# Enter image path when prompted
Masukkan path gambar: ./dataset/bg/bergoggles.jpg
```

---

## 🛠️ Tech Stack

### Core Technologies

| Technology | Version | Purpose |
|------------|---------|---------|
| **Python** | 3.7+ | Primary programming language |
| **OpenCV** | 4.x | Computer vision and image processing |
| **NumPy** | 1.19+ | Numerical computations and array operations |

### Computer Vision Techniques

- **Haar Cascade Classifiers** - Face and eye detection
- **CLAHE (Contrast Limited Adaptive Histogram Equalization)** - Image preprocessing
- **Canny Edge Detection** - Edge identification with adaptive thresholds
- **Morphological Operations** - Frame enhancement through dilation
- **Contour Analysis** - Shape and quality evaluation
- **HSV Color Space Analysis** - Material and color profiling

---

## 📁 Project Structure

```
LTI_WEEK2_VisionGuard/
│
├── main.py                          # Main application script
├── README.md                        # Project documentation
├── .gitignore                       # Git ignore rules
│
├── haarcascade/                     # Haar Cascade XML files
│   ├── haarcascade_frontalface_alt2.xml
│   ├── haarcascade_frontalface_alt.xml
│   ├── haarcascade_frontalface_default.xml
│   ├── haarcascade_eye.xml
│   └── haarcascade_eye_tree_eyeglasses.xml
│
└── dataset/                         # Test images and datasets
    └── bg/                          # Background images (optional)
```

### File Descriptions

- **`main.py`** - Contains all detection logic, heuristics, and UI components
- **`haarcascade/`** - Pre-trained Haar Cascade models for object detection
- **`dataset/`** - Sample images for testing and validation

---

## 🧠 How It Works

### Detection Pipeline

![Graph](assets/pipeline.svg)

### Key Algorithms

#### 1. Eye Prediction Algorithm

When only one eye is detected, the system predicts the second eye's position using facial anatomy ratios:

```python
# Inter-eye distance ≈ 30% of face width
eye_distance = 0.30 * face_width
predicted_position = detected_eye_x ± eye_distance
```

#### 2. Geometric Validation

Validates eye pairs using three criteria:

- **Horizontal Distance**: Must be 25-50% of face width
- **Vertical Alignment**: Difference < 15% of face height
- **Minimum Separation**: > 15% of face width

#### 3. Heuristic Scoring

Multi-metric approach combining:

- **40%** - Edge density (thick frames)
- **30%** - Contour quality
- **20%** - ROI area ratio
- **10%** - Color profile (transparent + dark)

#### 4. Classification Rules

Safety goggles must satisfy:

✓ Edge density > adaptive threshold  
✓ High contour quality  
✓ ROI > 18% of face area  
✓ < 3 valid contours  
✓ Bright area > 25% (transparent lenses)  
✓ Dark area > 5% (frame)  
✓ Total score > 0.15

---

## 📊 Performance Metrics

### Detection Parameters

| Parameter | Value | Adjustability |
|-----------|-------|---------------|
| Face Detection Scale | 1.01 | ✓ Tunable |
| Face Min Neighbors | 10 | ✓ Tunable |
| Face Min Size | 100x100 | ✓ Tunable |
| Eye Detection Scale | 1.01 | ✓ Tunable |
| Eye Min Neighbors | 5 | ✓ Tunable |
| Eye Size Range | 12-40% face width | ✓ Tunable |

### Optimization Features

- **CLAHE Preprocessing** - Enhances local contrast for better detection
- **Adaptive Thresholding** - Adjusts based on scene brightness
- **Temporal Filtering** - Stable detection across video frames
- **Multi-scale Detection** - Works with varying distances

---

<div align="center">

**⭐ Star this repository if you find it helpful!**

Made with ❤️ for Lumiatech Innovation Open Recruitment

</div>
