<div align="center">

# 🐾 Pawpularity

### Predicting the appeal of pet adoption photos for the [PetFinder.my – Pawpularity Score](https://www.kaggle.com/competitions/petfinder-pawpularity-score) competition

![Python](https://img.shields.io/badge/Python-3.7-FF6F00?style=for-the-badge&logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.4-FB8C00?style=for-the-badge&logo=tensorflow&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-YOLOv5-F4511E?style=for-the-badge&logo=pytorch&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-FFA000?style=for-the-badge&logo=scikit-learn&logoColor=white)
![Kaggle](https://img.shields.io/badge/Kaggle-PetFinder.my-FFB300?style=for-the-badge&logo=kaggle&logoColor=black)
![License](https://img.shields.io/badge/License-MIT-FF8F00?style=for-the-badge)

</div>

---

The **Pawpularity score** (0–100) measures how appealing a pet's adoption-profile
photo is. This project explores a **species-aware** modelling strategy: first
classify each photo as **cat** or **dog**, then train separate regression models
to predict the score for each species — and benchmark them against a single
combined model.

## 📑 Table of Contents

- [📖 Overview](#-overview)
- [💡 Key Insight](#-key-insight)
- [🔬 Pipeline](#-pipeline)
- [📂 Project Structure](#-project-structure)
- [📊 Results](#-results)
- [🚀 Getting Started](#-getting-started)
- [📁 Data](#-data)
- [📄 License](#-license)

## 📖 Overview

|                    |                                                            |
| ------------------ | ---------------------------------------------------------- |
| **Goal**           | Predict a pet photo's Pawpularity score (0–100)            |
| **Approach**       | Species classification → per-species score regression      |
| **Classification** | YOLOv5x6 object detection **and** a custom Conv2D CNN      |
| **Regression**     | Conv2D CNN, three variants: cats-only, dogs-only, all-pets |
| **Frameworks**     | TensorFlow/Keras (CNNs), PyTorch (YOLOv5)                  |

## 💡 Key Insight

Exploratory analysis shows dogs are, on average, noticeably **more "pawpular"**
than cats — the distributions are clearly different, which is what motivates
modelling the two species separately rather than pooling them.

<p align="center">
  <img src="plots/all_paw_distplot.jpeg" width="70%" alt="Pawpularity distribution for cats vs dogs" />
</p>

| Group  | Mean Pawpularity |
| ------ | :--------------: |
| 🐶 Dog |    **~42.1**     |
| 🐱 Cat |    **~34.5**     |
| Global |      ~38.0       |

## 🔬 Pipeline

```mermaid
flowchart TD
    PKL["📦 train.pkl<br/>YOLOv5 pre-labelled"]:::data
    PKL --> EDA["📓 eda_yolov5-result<br/>EDA + YOLOv5x6 detection"]:::nb
    EDA --> YT[("yolotrain.csv")]:::out
    EDA --> YV[("yolov5.csv")]:::out
    YT --> CLS["📓 classification_cats-dogs<br/>CNN classifier vs YOLOv5"]:::nb
    YT --> RC["📓 regression · cats"]:::nb
    YT --> RD["📓 regression · dogs"]:::nb
    YT --> RA["📓 regression · all pets"]:::nb
    RC --> SC[("🏆 Pawpularity scores")]:::out
    RD --> SC
    RA --> SC

    classDef data fill:#FFCC80,stroke:#E65100,stroke-width:2px,color:#3E2723;
    classDef nb fill:#FB8C00,stroke:#E65100,stroke-width:2px,color:#ffffff;
    classDef out fill:#FFE0B2,stroke:#FB8C00,stroke-width:1px,color:#5D4037;
```

All three regression notebooks share the same architecture: three
`Conv2D → AveragePooling2D` blocks followed by a stack of dense layers ending in
a single linear output, trained with MSE loss and RMSE as the metric.

<p align="center">
  <img src="plots/conv2d_classification_model.jpeg" width="55%" alt="CNN classifier architecture" />
</p>

## 📂 Project Structure

```
codes/       Jupyter notebooks (the full pipeline above)
data/        train.pkl, yolov5.csv, test.csv
plots/       distribution plots, training curves, confusion matrix, ROC
result/      model predictions (CSV) and the saved cat/dog classifier (.h5)
test-pic/    self-collected test photos
```

## 📊 Results

| Model                    | Task           | Metric         |   Score   |
| ------------------------ | -------------- | -------------- | :-------: |
| Cat/Dog Classifier (CNN) | Classification | Train accuracy | **81.3%** |
| Pawpularity — Cats       | Regression     | Val RMSE       | **~17.5** |
| Pawpularity — Dogs       | Regression     | Val RMSE       |  ~17.5 †  |
| Pawpularity — All pets   | Regression     | Val RMSE       |   ~20.7   |

> **Takeaway:** the per-species cat model (Val RMSE **~17.5**) clearly
> outperforms the single combined model (**~20.7**), confirming that splitting
> cats and dogs before regression helps.
>
> † The cached dog-model numbers come from a run made _before_ a label-mapping
> fix (the dog model had been training on cat images); re-run the dog notebook
> to refresh that row.

<table>
  <tr>
    <td align="center"><b>Confusion Matrix</b><br><img src="plots/conv2d_classification_confusion_matrix.jpeg" width="100%" /></td>
    <td align="center"><b>ROC Curve</b><br><img src="plots/conv2d_classification_ROC.jpeg" width="100%" /></td>
  </tr>
  <tr>
    <td align="center"><b>Regression Loss (cats)</b><br><img src="plots/regression_cat_loss.png" width="100%" /></td>
    <td align="center"><b>Regression RMSE (cats)</b><br><img src="plots/regression_cat_RMSE.png" width="100%" /></td>
  </tr>
</table>

## 🚀 Getting Started

The notebooks were authored on **Kaggle** and reference Kaggle dataset paths
(`/kaggle/input/...`). To run them elsewhere, point those paths at your local
copies of the data and images.

```bash
pip install -r requirements.txt
```

Key libraries: `tensorflow`/`keras`, `torch` + `ultralytics/yolov5` (detection
step), `scikit-learn`, `pandas`, `numpy`, `opencv-python`, `scikit-image`.

**Suggested run order:**

```
eda_yolov5-result  →  classification_cats-dogs  →  regression notebooks (cat / dog / all-pets)
```

## 📁 Data

- **Competition data** – the PetFinder Pawpularity training images and
  `train.csv` (not stored here; download from the Kaggle competition page).
- **`data/train.pkl`** – training table enriched with YOLOv5 species labels and
  bounding boxes (from the public _petfinder-eda-yolov5-obj-detection-tfrecords_
  notebook).
- **`test-pic/`** – a small set of self-collected cat/dog photos used to
  sanity-check the models outside the competition test set.

## 📄 License

[MIT](LICENSE) © 2022 KKKKSHI
