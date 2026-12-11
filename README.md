# Heart Disease Prediction using Machine Learning

Predicts the risk of heart disease from 13 clinical measurements using
supervised machine learning, with a Flask web interface.

> This is a learning project. It is not a medical diagnostic tool.

## Technologies

Python, Pandas, NumPy, scikit-learn, Flask, HTML/CSS

## Run it

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python train.py                  # downloads the data and trains the model
python app.py                    # open http://127.0.0.1:5000
```

Run the tests with `python -m pytest`.

## Dataset

[UCI Heart Disease](https://archive.ics.uci.edu/dataset/45/heart+disease),
Cleveland subset (`processed.cleveland.data`). `train.py` downloads it to
`data/`. Other copies of this data may code the columns differently, so use
this file.

## How it works

1. Missing values are filled in, numbers are scaled and categories are one-hot encoded.
2. Logistic regression, random forest and k-nearest neighbours are compared
   with 5-fold cross-validation on 80% of the rows.
3. The best one by ROC AUC is scored on the remaining 20% and saved.

## Project structure

| File | Purpose |
|---|---|
| `features.py` | Input fields and their allowed values |
| `train.py` | Model training and evaluation |
| `app.py` | Flask web app |
| `templates/`, `static/` | Web page and styling |
| `tests/` | Tests |

## Limitations

The dataset is small (about 300 patients from one clinic, collected in the
1980s), so the results may not apply to other people.
