"""The 13 input features, shared by training and the web app."""

# name: (label, minimum, maximum, step)
NUMERIC = {
    "age": ("Age (years)", 18, 100, 1),
    "trestbps": ("Resting blood pressure (mm Hg)", 80, 220, 1),
    "chol": ("Serum cholesterol (mg/dl)", 100, 600, 1),
    "thalach": ("Maximum heart rate achieved", 60, 220, 1),
    "oldpeak": ("ST depression induced by exercise", 0, 7, 0.1),
}

# name: (label, {value as coded in the UCI file: text shown to the user})
CATEGORICAL = {
    "sex": ("Sex", {0: "Female", 1: "Male"}),
    "cp": ("Chest pain type", {1: "Typical angina", 2: "Atypical angina",
                               3: "Non-anginal pain", 4: "No symptoms"}),
    "fbs": ("Fasting blood sugar above 120 mg/dl", {0: "No", 1: "Yes"}),
    "restecg": ("Resting ECG result", {0: "Normal", 1: "ST-T wave abnormality",
                                       2: "Left ventricular hypertrophy"}),
    "exang": ("Chest pain during exercise", {0: "No", 1: "Yes"}),
    "slope": ("Slope of peak exercise ST segment",
              {1: "Upsloping", 2: "Flat", 3: "Downsloping"}),
    "ca": ("Major vessels seen on fluoroscopy", {0: "0", 1: "1", 2: "2", 3: "3"}),
    "thal": ("Thallium scan result",
             {3: "Normal", 6: "Fixed defect", 7: "Reversible defect"}),
}

# These tests are often not done, so the form lets the user leave them blank.
OPTIONAL = {"ca", "thal"}

# Column order of processed.cleveland.data (the last column is the diagnosis).
COLUMNS = ["age", "sex", "cp", "trestbps", "chol", "fbs", "restecg",
           "thalach", "exang", "oldpeak", "slope", "ca", "thal", "num"]
FEATURES = COLUMNS[:-1]
