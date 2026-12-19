import joblib


def save_churn_model(model, model_path):
    joblib.dump(model, model_path)


def load_churn_model(model_path):
    try:
        return joblib.load(model_path)
    except FileNotFoundError:
        print(f"Model file not found at {model_path}. Returning None.")
        return None
