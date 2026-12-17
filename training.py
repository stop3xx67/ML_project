from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from preprocessing import NUMERICAL_FEATURES, CATEGORICAL_FEATURES
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression


def train_churn_model(X_train, y_train):
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', StandardScaler(), NUMERICAL_FEATURES),
            ('cat', OneHotEncoder(handle_unknown='ignore'), CATEGORICAL_FEATURES)
        ]
    )

    pipeline = Pipeline(
        steps=[
            ('preprocessor', preprocessor),
            ('classifier', LogisticRegression())
        ]
    )

    pipeline.fit(X_train, y_train)
    
    return pipeline
