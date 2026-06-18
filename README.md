# Pawpularity

Predicting the **Pawpularity** score of pet photos for the
[PetFinder.my – Pawpularity Score](https://www.kaggle.com/competitions/petfinder-pawpularity-score)
Kaggle competition.

The Pawpularity score (0–100) measures how appealing a pet's adoption-profile
photo is. This project explores a **species-aware** approach: first classify
each photo as **cat** or **dog**, then train separate regression models to
predict the score for each species, and compare them against a single
combined model.

## Motivation

Exploratory analysis on the training set shows dogs are, on average, more
"pawpular" than cats:

| Group  | Mean Pawpularity |
| ------ | ---------------- |
| Dog    | ~42.1            |
| Cat    | ~34.5            |
| Global | ~38.0            |

This gap motivates modelling cats and dogs separately rather than pooling all
pets into one regressor.

## Pipeline

```
train.pkl                       # PetFinder train set, pre-labelled cat/dog via YOLOv5
   │
   ├─ eda_yolov5-result.ipynb           EDA + YOLOv5x6 cat/dog detection on the test images
   │      └─► yolotrain.csv             training table with species label
   │      └─► yolov5.csv                test images with predicted species
   │
   ├─ classification_cats-dogs.ipynb    custom CNN cat/dog classifier (baseline vs YOLOv5)
   │      └─► conv2d_classification.csv, confusion matrix, ROC
   │
   └─ Pawpularity regression (Conv2D CNN, 224×224 input → single score)
          ├─ model_conv2d-regression-cat.ipynb    cats only        └─► regression_cat_result.csv
          ├─ model_conv2d-regression-dog.ipynb    dogs only
          └─ model_conv2d_all_pets.ipynb          cats + dogs      └─► regression_all-pet.csv

preprocess_test-dataset.ipynb           builds the self-collected test set (test.csv)
```

All three regression notebooks share the same architecture: three
`Conv2D → AveragePooling2D` blocks followed by a stack of dense layers ending
in a single linear output, trained with MSE loss and RMSE as the metric.

## Repository structure

```
codes/      Jupyter notebooks (the full pipeline above)
data/        train.pkl, yolov5.csv, test.csv
plots/       distribution plots, training curves, confusion matrix, ROC
result/      model predictions (CSV) and the saved cat/dog classifier (.h5)
test-pic/    self-collected test photos
```

## Data

- **Competition data** – the PetFinder Pawpularity training images and
  `train.csv` (not stored here; download from the Kaggle competition page).
- **`data/train.pkl`** – training table enriched with YOLOv5 species labels and
  bounding boxes (from the public "petfinder-eda-yolov5-obj-detection-tfrecords"
  notebook).
- **`test-pic/`** – a small set of self-collected cat/dog photos used to
  sanity-check the models outside the competition test set.

## Running

The notebooks were authored on **Kaggle** and reference Kaggle dataset paths
(`/kaggle/input/...`). To run them elsewhere you need to adjust those paths to
point at your local copies of the data and images.

Install dependencies with `pip install -r requirements.txt` (key libraries:
`tensorflow`/`keras`, `torch` + `ultralytics/yolov5` for the detection step,
`scikit-learn`, `pandas`, `numpy`, `opencv-python`, `scikit-image`).

Suggested order: `eda_yolov5-result` → `classification_cats-dogs` →
the three `regression` notebooks.

## License

[MIT](LICENSE) © 2022 KKKKSHI
