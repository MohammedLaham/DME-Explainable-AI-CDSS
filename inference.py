import pandas as pd
import numpy as np

def predict_structured(model, preprocessor, values):
    frame = pd.DataFrame([values])
    transformed = preprocessor.transform(frame)
    prediction = int(model.predict(transformed)[0])
    probabilities = model.predict_proba(transformed)[0]
    classes = list(model.classes_)
    ci1_index = classes.index(1)
    return {
        "class": prediction,
        "probability_ci1": float(probabilities[ci1_index])
    }
