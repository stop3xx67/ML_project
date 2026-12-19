from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from ml.preprocessing import CATEGORICAL_FEATURES, NUMERICAL_FEATURES
from schemas.churn import TrainingConfigChurn


def train_churn_model(X_train, y_train, config: TrainingConfigChurn):
    numerical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorial_features = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numerical_pipeline, NUMERICAL_FEATURES),
            ("cat", categorial_features, CATEGORICAL_FEATURES),
        ]
    )

    if config.model_type == "logreg":
        classifier = LogisticRegression
    elif config.model_type == "random_forest":
        classifier = RandomForestClassifier

    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", classifier(**config.hyperparameters)),
        ]
    )

    pipeline.fit(X_train, y_train)

    return pipeline
