from pathlib import Path

import joblib
import numpy as np
from sklearn.datasets import fetch_openml
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier


MODEL_PATH = Path(__file__).with_name("digit_model.pkl")


def main() -> None:
    # Download MNIST once; scikit-learn caches it for later runs.
    X, y = fetch_openml(
        "mnist_784",
        version=1,
        return_X_y=True,
        as_frame=False,
        parser="liac-arff",
    )
    y = y.astype(np.int64)

    # Keep a held-out test set for a fair accuracy estimate.
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )

    # MNIST pixels range from 0 to 255; scale them to the range 0 to 1.
    X_train = X_train.astype(np.float32) / 255.0
    X_test = X_test.astype(np.float32) / 255.0

    model = MLPClassifier(
        hidden_layer_sizes=(128,),
        max_iter=20,
        random_state=42,
    )
    model.fit(X_train, y_train)

    predictions = model.predict(X_test)
    accuracy = accuracy_score(y_test, predictions)
    print(f"Test accuracy: {accuracy:.2%}")

    joblib.dump(model, MODEL_PATH)
    print(f"Saved trained model to: {MODEL_PATH}")


if __name__ == "__main__":
    main()
