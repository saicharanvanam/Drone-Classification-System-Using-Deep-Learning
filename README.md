# Vision-Based-UAV-Detection-Using-Deep-Learning-Performance-Evaluation-and-Error-Analysis.
A robust deep learning system for **Bird vs Drone classification** using **spatial, temporal, and uncertainty-aware intelligence**.
This project extends traditional image classification into a **real-world aerial perception system** by integrating detection, tracking, trajectory analysis, and explainability.

---

## 🚀 Overview

Traditional classifiers fail in challenging aerial scenarios (small objects, motion blur, similar silhouettes).
This project proposes a **Hybrid Spatio-Temporal Pipeline** that combines:

* 📦 Object Detection
* 🎯 Multi-Object Tracking
* 📈 Trajectory Analysis
* 🧠 Image Classification
* ⚠️ Uncertainty Estimation
* 🔍 Explainability (Grad-CAM)
* 🔗 Decision Fusion Engine

---

## 🧠 System Architecture

```
Video Input
   ↓
Preprocessing (CLAHE + ROI Focus)
   ↓
YOLOv8 Detection
   ↓
Deep SORT Tracking
   ↓
Trajectory Buffer
   ↓
YOLOv8 Classification (with TTA)
   ↓
Motion Feature Extraction
   ↓
Uncertainty Estimation (Entropy + Confidence)
   ↓
Fusion Decision Engine
   ↓
Open-Set Output (Bird / Drone / Unknown)
```

---

## ✨ Key Features

* ✅ **Spatio-Temporal Intelligence** (combines vision + motion)
* ✅ **Deep SORT Tracking** for persistent object IDs
* ✅ **Trajectory-based classification refinement**
* ✅ **Test-Time Augmentation (TTA)** for robustness
* ✅ **Open-set recognition** (handles uncertain predictions)
* ✅ **Grad-CAM Explainability**
* ✅ **Hard Example Mining** for improved learning
* ✅ **Dual-model verification (optional)**

---

## 📊 Dataset

We curated a hybrid dataset (~13K images) from:

* Kaggle
* VisDrone
* UAVDT
* Google Open Images


## ⚙️ Core Technologies

* YOLOv8 (Detection + Classification)
* Deep SORT (Tracking)
* OpenCV (Image Processing)
* NumPy / PyTorch
* Grad-CAM (Explainability)

---

### 🔍 Observations

* Errors mostly occurred in:

  * Small/distant objects
  * Motion blur
  * Background confusion (sky)

---

## 🧠 Key Contributions

* Introduced **trajectory-aware classification**
* Designed **uncertainty-based decision system**
* Built **fusion engine combining spatial + temporal features**
* Improved robustness in **real-world aerial scenarios**

---


## 📷 Sample Outputs

* Detection + Tracking
* Classification labels with confidence
* Grad-CAM heatmaps
* Unknown class filtering

---

> This project transforms a simple classification task into a **robust aerial perception system** capable of handling real-world uncertainty using hybrid intelligence.
