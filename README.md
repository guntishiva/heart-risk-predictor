# Heart Disease Risk Predictor

A small full-stack machine-learning web app. A user enters 13 health measurements and the app returns a risk estimate.

**Stack:** Python, scikit-learn, pandas, Flask, HTML/CSS/JavaScript.
**Data:** UCI Cleveland heart disease dataset (303 patients, 13 features).
**Model:** Logistic Regression vs Random Forest compared with 5-fold cross-validation; best model saved with joblib (~80% test accuracy).

## Run it
```
pip install -r requirements.txt
python train.py      # trains and saves model.joblib
python app.py        # open http://127.0.0.1:5000
```

## How it works
1. `train.py` loads `data/heart.csv`, splits train/test, compares two models, saves the best.
2. `app.py` loads the model and serves a form (`/`) and a JSON prediction endpoint (`/predict`) with input validation.
3. `templates/index.html` sends the form to `/predict` and shows the result.

## Next steps
- Add a watsonx.ai explanation of the result
- Containerise with Docker and deploy on IBM Cloud

*Educational project. Not medical advice.*
