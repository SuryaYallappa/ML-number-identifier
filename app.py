import cv2
import joblib
import numpy as np
import streamlit as st
from streamlit_drawable_canvas import st_canvas

from predict import (
    MODEL_PATH,
    NoDigitsFoundError,
    digit_by_digit_words,
    predict_number_with_confidence,
    to_words,
)


@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model not found at {MODEL_PATH}. Run train.py first."
        )
    return joblib.load(MODEL_PATH)


def show_prediction(image: np.ndarray, model) -> None:
    try:
        number, confidences = predict_number_with_confidence(image, model)
    except NoDigitsFoundError as error:
        st.warning(str(error))
        return
    except ValueError as error:
        st.error(str(error))
        return

    st.success(to_words(number))
    st.write(f"Predicted digits: {number}")
    st.write(f"Digit by digit: {digit_by_digit_words(number)}")
    st.caption(
        "Estimated confidence by digit: "
        + ", ".join(
            f"{digit}: {confidence:.0%}"
            for digit, confidence in zip(number, confidences)
        )
    )
    uncertain_positions = [
        str(index + 1)
        for index, confidence in enumerate(confidences)
        if confidence < 0.75
    ]
    if uncertain_positions:
        st.warning(
            "The model is unsure about digit position(s) "
            f"{', '.join(uncertain_positions)}. Please check the written number."
        )
    if len(number) >= 8:
        st.warning(
            "Long-number warning: each digit adds a chance of error. "
            "Please check the prediction carefully."
        )


def main() -> None:
    st.set_page_config(page_title="Handwritten Number Recognition")
    st.title("Handwritten Number Recognition")
    st.write(
        "Write large, dark, separated digits. Crop uploaded images to the "
        "number and avoid printed text or ruled lines."
    )
    st.caption(
        "Real handwriting can differ from the MNIST training images. Check the "
        "predicted digits, especially where confidence is low."
    )

    try:
        model = load_model()
    except FileNotFoundError as error:
        st.error(str(error))
        st.stop()

    input_mode = st.radio("Choose input", ("Draw", "Upload"), horizontal=True)

    if input_mode == "Draw":
        canvas = st_canvas(
            fill_color="#FFFFFF",
            stroke_width=12,
            stroke_color="#000000",
            background_color="#FFFFFF",
            height=280,
            width=560,
            drawing_mode="freedraw",
            return_image_data=True,
            key="number_canvas",
        )
        if st.button("Recognize number", key="recognize_drawing"):
            if canvas.image_data is None:
                st.warning("Draw a number first.")
            else:
                show_prediction(canvas.image_data, model)
    else:
        uploaded_file = st.file_uploader(
            "Upload a cropped image",
            type=("png", "jpg", "jpeg", "bmp"),
        )
        if st.button("Recognize number", key="recognize_upload"):
            if uploaded_file is None:
                st.warning("Choose an image first.")
            else:
                image = cv2.imdecode(
                    np.frombuffer(uploaded_file.getvalue(), dtype=np.uint8),
                    cv2.IMREAD_GRAYSCALE,
                )
                if image is None:
                    st.error("Could not read that image file.")
                else:
                    show_prediction(image, model)


if __name__ == "__main__":
    main()
