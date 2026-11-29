import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import fetch_openml
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split


def load_mnist() -> tuple[np.ndarray, np.ndarray]:
    """Load MNIST once; scikit-learn caches the dataset after the first run."""
    images, labels = fetch_openml(
        "mnist_784",
        version=1,
        return_X_y=True,
        as_frame=False,
        parser="liac-arff",
    )
    return images, labels.astype(np.int64)


def show_examples(images: np.ndarray, labels: np.ndarray) -> None:
    """Display the first ten handwritten digits."""
    figure, axes = plt.subplots(1, 10, figsize=(15, 2))
    for axis, image, label in zip(axes, images[:10], labels[:10]):
        axis.imshow(image.reshape(28, 28), cmap="gray")
        axis.set_title(str(label))
        axis.axis("off")

    figure.tight_layout()
    plt.show()


def train_baseline(
    images: np.ndarray,
    labels: np.ndarray,
) -> tuple[LogisticRegression, np.ndarray, np.ndarray]:
    """Train a simple baseline model and return its test predictions."""
    X_train, X_test, y_train, y_test = train_test_split(
        images,
        labels,
        test_size=0.2,
        random_state=42,
        stratify=labels,
    )

    # Scale the pixel values from 0-255 to 0-1 after splitting the data.
    X_train = X_train.astype(np.float32) / 255.0
    X_test = X_test.astype(np.float32) / 255.0

    model = LogisticRegression(max_iter=200)
    model.fit(X_train, y_train)
    return model, X_test, y_test


def main() -> None:
    images, labels = load_mnist()
    print("Images shape:", images.shape)
    print("Labels shape:", labels.shape)
    print("First label:", labels[0])

    show_examples(images, labels)

    model, X_test, y_test = train_baseline(images, labels)
    predictions = model.predict(X_test[:5])
    digit_words = (
        "zero",
        "one",
        "two",
        "three",
        "four",
        "five",
        "six",
        "seven",
        "eight",
        "nine",
    )

    print(f"Logistic Regression test accuracy: {model.score(X_test, y_test):.2%}")
    for index, (prediction, actual) in enumerate(zip(predictions, y_test[:5])):
        print(
            f"Image #{index} -> {digit_words[prediction]} "
            f"(actual: {digit_words[actual]})"
        )


if __name__ == "__main__":
    main()
