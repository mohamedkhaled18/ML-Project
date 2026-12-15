[README.md](https://github.com/user-attachments/files/36361784/README.md)
# Machine Learning Project

Three machine learning problems solved end to end, with a Tkinter GUI that uses the saved models:

- **Part A (numerical data):** predict the selling price of a used car (Linear Regression and KNN Regressor).
- **Part B (image data):** classify flower photos into 5 classes (Logistic Regression, KNN, K-Means and a Voting ensemble).
- **Part C (text data):** classify Arabic news articles into 7 categories (Logistic Regression and Linear SVM).

The full project report is here: [Project report (PDF)](https://github.com/mohamedkhaled18/ML-Project/raw/main/ML%20Project%20Report%20-%20Parts%20A%2C%20B%20and%20C.pdf)

## Datasets

Large datasets are not stored in this repository. Download them and place them as shown:

| Part | Dataset | Link | Put it in |
|---|---|---|---|
| A | Vehicle dataset from CarDekho (`Car details v3.csv`) | https://www.kaggle.com/datasets/nehalbirla/vehicle-dataset-from-cardekho/data?select=Car+details+v3.csv | `datasets/` |
| B | Flowers Recognition (5 classes: daisy, dandelion, rose, sunflower, tulip) | https://www.kaggle.com/datasets/alxmamaev/flowers-recognition | `datasets/flowers/<class_name>/` |
| C | SANAD, Khaleej subset (`Khaleej.zip`, 7 classes) | https://data.mendeley.com/datasets/57zpx667y9/2/files/ea2ea04f-ca99-4642-9388-c9fcea43d172 | `datasets/` |

The notebooks use the raw data as released and do all the preprocessing themselves.

## Repository structure

```
ML-Project/
├── numeric_part_a.ipynb               Part A: car price regression
├── images_part_c.ipynb                Part B: flower image classification
├── text_classification_part_c.ipynb   Part C: Arabic news classification
├── gui/                               the GUI (main.py runs the 3 tabs)
├── models/                            saved models used by the GUI
├── datasets/                          Car details v3.csv (other datasets: see the links above)
├── ML Project Report - Parts A, B and C.pdf   project report
├── requirements.txt
└── README.md
```

## Installation

Python 3.11 or newer is needed (the notebooks were run on Python 3.13).

```bash
git clone https://github.com/mohamedkhaled18/ML-Project.git
cd ML-Project
pip install -r requirements.txt
```

## Run the notebooks

1. Download the dataset of the part you want and put it in the folder written in the table above.
2. Open the notebook with Jupyter (`jupyter notebook`) and run all cells from the project folder.
3. Each notebook saves its trained model in `models/`:
   - Part A: `models/regression_models.pkl`
   - Part B: `models/image_models.pkl`
   - Part C: `models/classification_models.pkl`

All splits and models use a fixed `random_state`, so the results are the same on every run.

## Run the GUI

From the project folder:

```bash
python gui/main.py
```

The GUI has three tabs (car price in `gui_part_a.py`, flower image in `gui_part_b.py`, Arabic text in `gui_part_c.py`), all started from `main.py`. It loads the saved models from `models/` and does not retrain anything. The saved models are already in `models/`, so the notebooks do not need to be run first. The first run of the text tab downloads the NLTK Arabic stopword list, so it needs an internet connection once.

## Results summary (test set)

| Part | Best model | Main result |
|---|---|---|
| A | KNN Regressor (K = 5) | MAE 83,902, RMSE 128,172, R² 0.905 |
| B | Voting (KNN + Logistic Regression) | Accuracy 0.480 |
| C | Logistic Regression (C = 1000) | Accuracy 0.971 (Linear SVM: 0.970) |

See the report for the full metrics, confusion matrices and discussion.

## Team

| Name | Part |
|---|---|
| محمد خالد محمد مصطفى | A |
| زياد ياسر زكريا عباس | A |
| عبدالرحمن وائل فائق عرفه | B |
| محمد أحمد محمد محمد | B |
| عمر محمد هاشم عثمان | C |
| سيف أحمد سعد عبدالفتاح علي | C |
| مصطفى محمد جاد الكريم بربري | GUI |
