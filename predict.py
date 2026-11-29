import argparse
from pathlib import Path
from typing import Any

import cv2
import joblib
import numpy as np
from num2words import num2words


MODEL_PATH = Path(__file__).with_name("digit_model.pkl")
MAX_IMAGE_DIMENSION = 1000
MAX_NUMBER_DIGITS = 12
DIGIT_WORDS = (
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


class NoDigitsFoundError(ValueError):
    """Raised when an image contains no usable digit-shaped regions."""
    

def _merge_split_strokes(
    boxes: list[tuple[int, int, int, int]],
) -> list[tuple[int, int, int, int]]:
    # Join vertically separated parts of a digit when their x-ranges overlap.
    merged = sorted(boxes, key=lambda box: (box[0], box[1]))
    changed = True
    while changed:
        changed = False
        for i, first in enumerate(merged):
            x1, y1, w1, h1 = first
            for j in range(i + 1, len(merged)):
                x2, y2, w2, h2 = merged[j]
                overlap = min(x1 + w1, x2 + w2) - max(x1, x2)
                overlap_ratio = overlap / min(w1, w2)
                vertical_gap = max(0, max(y1, y2) - min(y1 + h1, y2 + h2))
                max_gap = max(8, round(min(h1, h2) * 0.12))
                if overlap_ratio >= 0.3 and vertical_gap <= max_gap:
                    left = min(x1, x2)
                    top = min(y1, y2)
                    right = max(x1 + w1, x2 + w2)
                    bottom = max(y1 + h1, y2 + h2)
                    merged[i] = (left, top, right - left, bottom - top)
                    del merged[j]
                    changed = True
                    break
            if changed:
                break
    return sorted(merged, key=lambda box: box[0])


def _prepare_digit(
    thresholded: np.ndarray,
    box: tuple[int, int, int, int],
    max_size: int = 20,
    center_by_mass: bool = True,
) -> np.ndarray:
    x, y, width, height = box
    digit = thresholded[y : y + height, x : x + width]

    scale = min(max_size / width, max_size / height)
    new_width = max(1, round(width * scale))
    new_height = max(1, round(height * scale))
    interpolation = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
    resized = cv2.resize(digit, (new_width, new_height), interpolation=interpolation)

    canvas = np.zeros((28, 28), dtype=np.uint8)
    left = (28 - new_width) // 2
    top = (28 - new_height) // 2
    canvas[top : top + new_height, left : left + new_width] = resized
    moments = cv2.moments(canvas)
    if center_by_mass and moments["m00"]:
        center_x = moments["m10"] / moments["m00"]
        center_y = moments["m01"] / moments["m00"]
        shift_x = 13.5 - center_x
        shift_y = 13.5 - center_y
        transform = np.float32([[1, 0, shift_x], [0, 1, shift_y]])
        canvas = cv2.warpAffine(
            canvas,
            transform,
            (28, 28),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0,
        )
    return canvas


def _read_grayscale_image(image_input: str | Path | np.ndarray) -> np.ndarray:
    if isinstance(image_input, np.ndarray):
        image = image_input
        if image.ndim == 3 and image.shape[2] == 4:
            image = cv2.cvtColor(image, cv2.COLOR_RGBA2GRAY)
        elif image.ndim == 3 and image.shape[2] == 3:
            image = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        elif image.ndim != 2:
            raise ValueError("The image must be grayscale, RGB, or RGBA.")

        if image.dtype != np.uint8:
            if np.issubdtype(image.dtype, np.floating) and image.size and image.max() <= 1:
                image = image * 255
            image = np.clip(image, 0, 255).astype(np.uint8)
    else:
        image = cv2.imread(str(image_input), cv2.IMREAD_GRAYSCALE)
        if image is None:
            raise ValueError(f"Could not read the image: {image_input}")

    scale = min(1.0, MAX_IMAGE_DIMENSION / max(image.shape))
    if scale < 1:
        image = cv2.resize(
            image,
            None,
            fx=scale,
            fy=scale,
            interpolation=cv2.INTER_AREA,
        )
    if min(image.shape) < 31:
        raise ValueError("The image must be at least 31 pixels wide and tall.")
    return image


def _same_digit_row(
    first: tuple[int, int, int, int],
    second: tuple[int, int, int, int],
) -> bool:
    x1, y1, w1, h1 = first
    x2, y2, w2, h2 = second
    vertical_overlap = max(0, min(y1 + h1, y2 + h2) - max(y1, y2))
    overlap_ratio = vertical_overlap / min(h1, h2)
    horizontal_gap = max(0, max(x1, x2) - min(x1 + w1, x2 + w2))
    return overlap_ratio >= 0.3 and horizontal_gap <= 1.5 * max(h1, h2)


def _group_digit_rows(
    boxes: list[tuple[int, int, int, int]],
) -> list[list[tuple[int, int, int, int]]]:
    remaining = sorted(boxes, key=lambda box: (box[1], box[0]))
    rows = []
    while remaining:
        row = [remaining.pop(0)]
        changed = True
        while changed:
            changed = False
            for box in remaining[:]:
                if any(_same_digit_row(box, member) for member in row):
                    row.append(box)
                    remaining.remove(box)
                    changed = True
        rows.append(sorted(row, key=lambda box: box[0]))
    return rows


def _select_digit_row(
    rows: list[list[tuple[int, int, int, int]]],
    image: np.ndarray,
) -> list[tuple[int, int, int, int]]:
    height, _ = image.shape

    def score(row: list[tuple[int, int, int, int]]) -> float:
        brightness = np.mean(
            [image[y : y + h, x : x + w].mean() for x, y, w, h in row]
        )
        median_height = np.median([box[3] for box in row])
        return len(row) + 5 * brightness / 255 + 0.5 * median_height / height

    return max(rows, key=score)


def predict_number_with_confidence(
    image_input: str | Path | np.ndarray,
    model: Any,
) -> tuple[str, list[float]]:
    """Return left-to-right digit predictions and their estimated confidence."""
    image = _read_grayscale_image(image_input)
    denoised = cv2.GaussianBlur(image, (5, 5), 0)
    thresholded = cv2.adaptiveThreshold(
        denoised,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        31,
        15,
    )
    contours, _ = cv2.findContours(
        thresholded,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE,
    )

    height, width = image.shape
    min_height = max(18, round(height * 0.045))
    min_width = max(4, round(width * 0.012))
    min_area = max(80, round(height * width * 0.00012))
    boxes = []
    for contour in contours:
        x, y, box_width, box_height = cv2.boundingRect(contour)
        aspect_ratio = box_width / box_height
        away_from_border = (
            x > 1
            and y > 1
            and x + box_width < width - 1
            and y + box_height < height - 1
        )
        if (
            box_width * box_height >= min_area
            and box_height >= min_height
            and box_width >= min_width
            and 0.06 <= aspect_ratio <= 2.5
            and away_from_border
        ):
            boxes.append((x, y, box_width, box_height))

    boxes = _merge_split_strokes(boxes)
    if not boxes:
        raise NoDigitsFoundError(
            "No digits found. Try a darker, larger number on a plain background."
        )

    row = _select_digit_row(_group_digit_rows(boxes), denoised)
    if len(row) > MAX_NUMBER_DIGITS:
        raise ValueError(
            f"Detected {len(row)} marks. Crop the image to just the number "
            f"(up to {MAX_NUMBER_DIGITS} digits)."
        )

    digit_images = [_prepare_digit(thresholded, box) for box in row]
    samples = np.stack(digit_images).reshape(len(digit_images), 784)
    samples = samples.astype(np.float32) / 255.0
    probabilities = model.predict_proba(samples)
    predictions = probabilities.argmax(axis=1)
    confidences = []
    alternate_thresholded = cv2.adaptiveThreshold(
        denoised,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        51,
        5,
    )
    for index, box in enumerate(row):
        primary_confidence = float(probabilities[index].max())
        confidences.append(primary_confidence)
        if primary_confidence >= 0.75:
            continue

        alternate_image = _prepare_digit(
            alternate_thresholded,
            box,
            max_size=18,
            center_by_mass=False,
        )
        alternate_sample = alternate_image.reshape(1, 784).astype(np.float32) / 255.0
        alternate_probabilities = model.predict_proba(alternate_sample)[0]
        alternate_confidence = float(alternate_probabilities.max())
        if alternate_confidence >= primary_confidence + 0.15:
            predictions[index] = alternate_probabilities.argmax()
            confidences[index] = min(primary_confidence, alternate_confidence)

    number = "".join(str(int(digit)) for digit in predictions)
    return number, confidences


def predict_number(image_path: str | Path | np.ndarray, model: Any) -> str:
    """Find separate digits in an image or image array and return their digit string."""
    number, _ = predict_number_with_confidence(image_path, model)
    return number


def to_words(number_string: str) -> str:
    """Convert a digit string to whole-number words with the digits in brackets."""
    if not number_string or not number_string.isdigit():
        raise ValueError("The number must contain one or more digits only.")
    return f"{num2words(int(number_string))} ({number_string})"


def digit_by_digit_words(number_string: str) -> str:
    """Return a separate word for each digit (for comparison)."""
    if not number_string or not number_string.isdigit():
        raise ValueError("The number must contain one or more digits only.")
    return " ".join(DIGIT_WORDS[int(digit)] for digit in number_string)


def main() -> None:
    parser = argparse.ArgumentParser(description="Read handwritten digits in an image.")
    parser.add_argument("image_path", help="Path to a cropped image containing a number")
    args = parser.parse_args()

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model not found at {MODEL_PATH}. Run train.py first."
        )

    model = joblib.load(MODEL_PATH)
    number = predict_number(args.image_path, model)
    print(to_words(number))
    print(f"Digit by digit: {digit_by_digit_words(number)}")
    if len(number) >= 8:
        print("Warning: long numbers are more likely to contain a recognition error.")


if __name__ == "__main__":
    main()
