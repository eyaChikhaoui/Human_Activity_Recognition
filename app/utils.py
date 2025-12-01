import numpy as np
import pickle

activity_labels = {
    1: "Marche",
    2: "Monte des escaliers",
    3: "Descente des escaliers",
    4: "Assis",
    5: "Debout",
    6: "Allongé"
}


def load_model(path):
    return pickle.load(open(path, "rb"))

def load_scaler(path):
    return pickle.load(open(path, "rb"))

def predict_activity(model, scaler, features):
    features = np.array(features).reshape(1, -1)
    features = scaler.transform(features)
    pred = model.predict(features)[0]
    return activity_labels[int(pred)]
