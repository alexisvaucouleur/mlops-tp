# src/train.py (avec MLflow)
import os
import joblib
import pandas as pd
import mlflow
import mlflow.sklearn

from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB


# --- Config MLflow ---
# Par défaut, MLflow va créer un dossier local "mlruns" à la racine du projet.
# Si tu veux pointer ailleurs : mlflow.set_tracking_uri("file:./mlruns")
mlflow.set_experiment("Analyse de Sentiments Twitter")


def build_lr_pipeline():
    """Pipeline TF-IDF + Régression Logistique."""
    return Pipeline([
        ("tfidf", TfidfVectorizer(
            max_features=100000,
            ngram_range=(1, 2),
            min_df=2
        )),
        ("clf", LogisticRegression(
            max_iter=1000,
            solver="lbfgs"
        ))
    ])


def build_nb_pipeline():
    """Pipeline TF-IDF + Naive Bayes Multinomial."""
    return Pipeline([
        ("tfidf", TfidfVectorizer(
            max_features=100000,
            ngram_range=(1, 2),
            min_df=2
        )),
        ("clf", MultinomialNB(alpha=1.0))
    ])


def train_model(model_name: str, pipeline: Pipeline):
    """Entraîne un modèle et logge les infos avec MLflow."""
    with mlflow.start_run(run_name=model_name):
        # Charger les données
        train_df = pd.read_csv(os.path.join('data', 'train.csv'))
        X_train = train_df['text'].astype(str)
        y_train = train_df['sentiment'].astype(int)

        # Logger des méta-infos utiles
        mlflow.log_param("model_type", model_name)
        mlflow.log_param("train_size", len(X_train))

        # Logger les hyperparams issus du pipeline
        params = pipeline.get_params()
        # Paramètres TF-IDF
        if "tfidf__ngram_range" in params:
            mlflow.log_param("tfidf_ngram_range", params["tfidf__ngram_range"])
        if "tfidf__max_features" in params:
            mlflow.log_param("tfidf_max_features", params["tfidf__max_features"])
        if "tfidf__min_df" in params:
            mlflow.log_param("tfidf_min_df", params["tfidf__min_df"])

        # Paramètres spécifiques aux modèles
        if model_name == "LogisticRegression":
            if "clf__max_iter" in params:
                mlflow.log_param("clf_max_iter", params["clf__max_iter"])
            if "clf__solver" in params:
                mlflow.log_param("clf_solver", params["clf__solver"])
        elif model_name == "NaiveBayes":
            if "clf__alpha" in params:
                mlflow.log_param("clf_alpha", params["clf__alpha"])

        # Entraînement
        print(f"Entraînement du modèle {model_name}...")
        pipeline.fit(X_train, y_train)
        print("Entraînement terminé.")

        # Sauvegarde locale pour compat avec le reste du TP
        os.makedirs('models', exist_ok=True)
        local_model_path = os.path.join('models', f'{model_name.lower()}_pipeline.joblib')
        joblib.dump(pipeline, local_model_path)
        print(f"Modèle {model_name} sauvegardé localement → {local_model_path}")

        # Log du modèle comme artefact MLflow
        mlflow.sklearn.log_model(pipeline, artifact_path=f"{model_name}_pipeline")
        print(f"Modèle {model_name} et paramètres loggés avec MLflow.")


if __name__ == "__main__":
    # Pipeline + run : Régression Logistique
    lr_pipeline = build_lr_pipeline()
    train_model("LogisticRegression", lr_pipeline)

    # Pipeline + run : Naive Bayes
    nb_pipeline = build_nb_pipeline()
    train_model("NaiveBayes", nb_pipeline)
