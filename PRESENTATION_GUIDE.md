# Handwritten Number Recognition

## What this project does

This project reads a handwritten number from a cropped photo or a drawing. It
tries to find the separate digits, predicts each digit from 0 to 9, joins the
predictions into a number, and converts that number into English words.

For example:

```text
Input:  a picture of 123
Output: one hundred and twenty-three (123)
```

The program classifies each digit separately, but it combines the results
before converting the number to words. It does not convert `123` into
"one two three" unless the digit-by-digit option is requested.

## A short presentation summary

> I built a handwritten-number recognition program using the MNIST dataset and
> a scikit-learn neural network. The model learns to classify individual digits.
> For a photo, OpenCV cleans the image, finds and orders digit-shaped regions,
> and converts each region to the 28-by-28 format the model expects. The
> predictions are joined and displayed as a whole number in words. The project
> demonstrates the full machine-learning pipeline, while also showing why
> clean training accuracy does not guarantee perfect recognition of real
> handwriting.

## The whole workflow

```text
TRAINING
MNIST images and labels
        |
        v
Stratified 80/20 split -> scale pixels -> train MLPClassifier
        |                                     |
        v                                     v
Held-out test accuracy                 digit_model.pkl

PREDICTION
Photo upload or drawing
        |
        v
Grayscale -> resize if needed -> blur -> adaptive threshold
        |
        v
Find contours -> filter noise -> merge some split strokes
        |
        v
Group boxes into rows -> select one row -> sort left to right
        |
        v
Prepare each digit as a 28x28 MNIST-style image
        |
        v
Classify each digit -> join digit labels, e.g. "123"
        |
        v
Convert to words -> show result and warnings
```

Training and prediction are separate. Training creates a reusable model file;
the application loads that file so it does not train again every time it runs.

## Project files

| File | Purpose |
|---|---|
| `train.py` | Downloads MNIST if needed, trains the MLP, reports test accuracy, and saves `digit_model.pkl`. |
| `predict.py` | Contains image preparation, contour segmentation, digit prediction, number-to-words conversion, and a command-line interface. |
| `app.py` | Streamlit user interface for drawing or uploading a number and viewing the result. |
| `mnist_start.py` | Optional earlier Logistic Regression baseline and MNIST example viewer. It is not needed to run the MLP application. |
| `digit_model.pkl` | The trained model saved by `train.py` and loaded by `predict.py` and `app.py`. |
| `requirements.txt` | Lists the Python packages used by the project. |
| `.venv/` | Project-specific Python environment; it should not be deleted if you want to use the current installation. |

## 1. Training the digit model

### The MNIST dataset

`train.py` loads MNIST through scikit-learn's `fetch_openml` function. MNIST
contains 70,000 grayscale images of handwritten digits:

- Each image is 28 pixels wide and 28 pixels tall.
- Each pixel is represented by a value from 0 (black) to 255 (white).
- Each image has a label from 0 through 9.
- A flattened image therefore has 28 x 28 = 784 input values.

The labels are converted to integers. The `liac-arff` parser is specified so
OpenML can read the dataset in this project's Python environment.

### Train/test split

The code uses `train_test_split` with `test_size=0.2`. That means:

- 56,000 images are used to fit the model.
- 14,000 images are held back to measure performance.

The held-out examples are not used to fit the model. This makes the test score
more informative than measuring accuracy on the same images used for learning.
`stratify=y` keeps the proportions of the ten digit classes similar in both
sets. `random_state=42` makes the split repeatable.

### Pixel scaling

The pixel values are changed from the range 0-255 to 0-1 by dividing by 255:

```python
X_train = X_train.astype(np.float32) / 255.0
```

Scaling keeps the inputs in a consistent, smaller numeric range. Neural
networks generally train more reliably when their input values are scaled.
The same scaling is applied to the held-out test data.

### The neural network

The model is an `MLPClassifier` (Multi-Layer Perceptron), configured with:

```python
MLPClassifier(
    hidden_layer_sizes=(128,),
    max_iter=20,
    random_state=42,
)
```

In plain language:

1. The input layer receives 784 pixel values.
2. One hidden layer has 128 neurons. The neurons learn combinations of pixels
   that help distinguish digit shapes.
3. The classifier outputs a score for each of the ten digit classes.
4. During training, the model adjusts its weights to reduce classification
   errors. scikit-learn's default MLP settings use ReLU in the hidden layer and
   the Adam optimizer.
5. `max_iter=20` limits training to 20 iterations/epochs for this solver. A
   convergence warning can appear because this is a deliberately small limit;
   it does not by itself mean that training failed.

### Evaluation and saving

After fitting, `train.py` predicts labels for the 14,000 held-out images and
prints accuracy:

```text
accuracy = correct predictions / all test predictions
```

The earlier recorded run achieved **97.85% test accuracy on MNIST**. Treat this
as a result from that run, not a guarantee of photo accuracy. The exact score
is printed whenever training runs.

Finally, `joblib.dump` writes the fitted model to `digit_model.pkl`. The fitted
weights and class information are saved, so future prediction runs can load
them without downloading and training again.

### What the older baseline is for

`mnist_start.py` is an educational baseline using Logistic Regression. It also
loads and splits MNIST, displays example digits, and reports a score. The main
application uses the MLP saved by `train.py`, not the Logistic Regression
baseline. Comparing the two helps explain why different algorithms can perform
differently on the same data.

## 2. Reading a photo or drawing

The main prediction pipeline is in `predict.py`, especially
`predict_number_with_confidence`. It performs traditional image processing
before asking the trained model to classify anything.

### Step A: Read and normalize the image

`_read_grayscale_image` accepts an image path or a NumPy image array:

- Image files are loaded in grayscale using OpenCV.
- RGB or RGBA arrays are converted to grayscale.
- Images larger than 1,000 pixels on their longest side are reduced.
- Images smaller than 31 pixels in either dimension are rejected.

Grayscale reduces the problem to brightness instead of separate red, green,
and blue channels. Resizing large photos makes later processing more manageable.

### Step B: Reduce noise and make a binary image

The image is smoothed with a 5-by-5 Gaussian blur. This softens tiny variations
such as paper texture and sensor noise.

Next, the program applies Gaussian adaptive thresholding:

```python
cv2.adaptiveThreshold(
    denoised,
    255,
    cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
    cv2.THRESH_BINARY_INV,
    31,
    15,
)
```

The `31` is the local neighborhood size, and `15` is the constant subtracted
from the local threshold. Unlike one global brightness cutoff, adaptive
thresholding computes thresholds from nearby pixels, which can help when a
photo has uneven lighting. `THRESH_BINARY_INV` makes dark handwriting white
and the background black, which is convenient for finding contours.

### Step C: Find and filter digit-shaped regions

`cv2.findContours` finds the outside boundaries of white regions. Each contour
can become a bounding box: its left and top position, width, and height.

The program filters boxes using image-relative size limits, an aspect-ratio
range, and a check that rejects boxes touching the image border. This is meant
to discard small specks and page-edge artifacts. These are practical
heuristics, not a perfect digit detector: tiny writing may be rejected, and
large background marks may still be accepted.

### Step D: Merge, group, and order boxes

Some handwritten digits can consist of multiple separated strokes. The
`_merge_split_strokes` helper joins boxes when their horizontal ranges overlap
enough and their vertical gap is small.

`_group_digit_rows` groups boxes whose vertical positions overlap and whose
horizontal gap is not too large. `_select_digit_row` then chooses one row using
the number of boxes, their brightness, and their typical height. The selected
boxes are ordered from left to right.

The program supports up to 12 detected digits. This limit helps prevent
background texture from being reported as an extremely long number. It also
means this implementation expects one number on one row; multiple lines are
not read as a complete page.

### Step E: Convert each box to the model's input format

The MLP was trained on 28-by-28 images, so each detected digit must be prepared
to match that shape. `_prepare_digit`:

1. Crops the digit from its bounding box.
2. Resizes it to fit inside a 20-by-20 area while keeping its proportions.
3. Places it on a black 28-by-28 canvas.
4. Shifts the foreground so its center of mass is near the canvas center.

The result is flattened from 28-by-28 pixels to 784 values and divided by 255,
just like the MNIST training data.

Matching the training format matters: if the model sees a very different scale,
position, background, or polarity at prediction time, its accuracy can drop.

### Step F: Predict and handle uncertain digits

The model returns probabilities for the digit classes. The class with the
largest score is the initial prediction for that box. The predictions are
joined in order; for example, labels `1`, `2`, `3` become the string `"123"`.

For a digit whose top score is below 0.75, the code tries a second image
preparation using a different adaptive threshold and a slightly smaller digit.
It changes the digit label only if the alternate pass is more confident by at
least 0.15. The reported confidence remains conservative when the label changes,
so the interface can still warn the user.

These confidence values are model scores, not guaranteed probabilities that
the prediction is correct. A neural network can be confidently wrong.

### Step G: Convert the result to words

`to_words` uses the `num2words` library to convert the joined digit string into
a whole number in English:

```text
"99"  -> "ninety-nine (99)"
"123" -> "one hundred and twenty-three (123)"
```

`digit_by_digit_words` provides a separate reading option, such as
`"one two three"`. This is useful for identifiers or codes where each character
must be read separately.

## 3. The Streamlit interface

`app.py` provides two input modes:

- **Draw:** the canvas lets a user write a number on screen.
- **Upload:** the user selects a PNG, JPEG, or BMP image.

The app loads the saved model once with Streamlit's resource cache. It then
shows the whole-number wording, the predicted digit string, the digit-by-digit
version, and estimated confidence for each digit. It warns when a confidence
score is low and when a result has eight or more digits.

The code handles common input issues, including unreadable files, images with
no detected digits, and numbers that exceed the digit limit.

## Current demo readiness note

In the checked environment, importing `app.py` raised a Streamlit API exception
while `streamlit-drawable-canvas` was registering its component. The checked
versions were Streamlit 1.67.0 and `streamlit-drawable-canvas` 0.13.0. The
message said the component needed an `asset_dir` declaration. The prediction
module and saved model loaded, but the drawing UI should be tested and this
compatibility issue fixed before relying on a live app demo.

Do not treat an HTTP response from the Streamlit server alone as proof that the
page rendered correctly. Check the terminal and browser for component errors.

## How to run it

Open PowerShell in the project folder and activate the virtual environment:

```powershell
.\.venv\Scripts\Activate.ps1
```

Train or retrain the MLP only when needed:

```powershell
python train.py
```

Training downloads MNIST from OpenML if it is not already cached and saves
`digit_model.pkl`. It can take time.

Run a prediction from an image file:

```powershell
python predict.py path\to\your_number.jpg
```

Try to use an image cropped to one row of large, dark, separated digits. Avoid
ruled lines, printed text, shadows, and busy backgrounds.

The Streamlit command is:

```powershell
streamlit run app.py
```

However, fix and test the drawing component compatibility issue described above
before using this as the live presentation demo.

## Strengths and limitations

### Strengths

- Uses a standard labeled dataset and a held-out test split.
- Saves the trained model so it does not need to retrain for every prediction.
- Applies adaptive thresholding to handle some uneven lighting.
- Attempts to remove specks, merge some split strokes, and identify one row.
- Shows the predicted digits and per-digit uncertainty warnings.

### Limitations

- MNIST images are clean, centered, 28-by-28 images; phone photos of handwriting
  have different lighting, scale, pen thickness, angle, paper texture, and
  writing styles. This difference is called **domain shift**.
- The image segmentation and digit classifier are separate sources of error.
  If a digit is split, merged with another digit, or not detected, a strong
  classifier cannot fix the wrong crop.
- The current implementation expects digits to be separated and placed on one
  row. Touching digits, multiple lines, ruled paper, and nearby printed text
  can confuse contour detection.
- Merging strokes and selecting a row use geometric heuristics. They work for
  some cases but can also merge neighboring marks or choose the wrong row.
- The 97.85% result is measured on the MNIST test split, not on the user's own
  photos. It should not be presented as real-world photo accuracy.
- A long string is more likely to contain at least one error. Always check the
  individual predicted digits.
- The confidence score is useful as a warning signal, but is not a guarantee
  or a formally calibrated probability.

## How to improve it professionally

1. **Collect representative data.** Save examples of the actual handwriting
   and camera conditions the app must support. Label individual digit crops
   from 0 to 9.
2. **Create a separate validation/test set.** Do not use the test examples to
   tune preprocessing or train the model. If practical, keep writers separate
   across train and test splits so the test better measures performance on new
   people.
3. **Measure more than overall accuracy.** Use a confusion matrix and
   per-digit precision, recall, and F1-score to discover whether particular
   digits, such as 4 versus 9, are often confused.
4. **Review segmentation errors separately.** Track missed digits, extra
   contours, merged digits, and incorrect digit classifications as different
   error categories.
5. **Compare a CNN.** A convolutional neural network can learn local shapes and
   spatial patterns directly from the 2D image. It is a natural next experiment
   because this is an image-classification problem. Keep the same held-out
   evaluation data when comparing models.
6. **Tune training carefully.** More epochs or more data may help, but should
   be evaluated on validation data. More training alone does not guarantee
   better generalization.
7. **Make uncertainty actionable.** If the top two class scores are close,
   show alternate digit choices or ask the user to confirm the digit instead
   of silently committing to one number.

## Useful presentation vocabulary

| Term | Beginner-friendly meaning |
|---|---|
| Feature | A value the model uses as input. Here, each of the 784 pixel intensities is a feature. |
| Label | The correct answer attached to an example image, from 0 to 9. |
| Training set | Examples used to adjust the model's weights. |
| Test set | Separate examples used to estimate performance after training. |
| MLP | A neural network made from layers of connected neurons; here it classifies flattened digit images. |
| Epoch / iteration | A pass through the training data used by the optimization process. |
| Accuracy | The fraction of test predictions that are correct. |
| Precision | Of the examples predicted as a particular class, the fraction that truly belong to that class. This is different from overall accuracy. |
| Recall | Of the true examples of a class, the fraction the model successfully finds. |
| Thresholding | Turning brightness values into foreground/background pixels. |
| Contour | A detected boundary around a connected foreground region. |
| Bounding box | A rectangle around a detected region, described by position, width, and height. |
| Domain shift | A difference between the data used for training and the data seen in real use. |
| Inference | Using a trained model to make a prediction on new input. |

## Possible presentation questions

### Why use MNIST?

It is a well-known, labeled dataset of handwritten digits and gives the project
a straightforward starting point for supervised learning. Its clean format
also makes it easier to explain training before adding photo preprocessing.

### Why split the data?

The model needs examples to learn from and separate examples to evaluate it.
Testing on training images would make the score overly optimistic.

### Does 97.85% mean the app is 97.85% accurate on phone photos?

No. That number is from the held-out MNIST test data. Phone photos have
different backgrounds and handwriting styles, so the real-world accuracy must
be measured separately on representative photos.

### Why classify each digit separately?

MNIST has labels for individual digits. The program detects each digit, asks the
classifier for one label per crop, then joins those labels to reconstruct the
whole number.

### Why can a clear handwritten digit still be wrong?

The written shape may differ from the examples the model learned. Preprocessing
can also crop or center the digit differently. A model's confidence can be high
even when its answer is wrong.

### What would you improve next?

I would collect labeled examples from real users and photos, evaluate on a
writer-separated test set, analyze a confusion matrix, improve segmentation,
and compare the MLP with a CNN.

## Suggested slide order

1. **Problem:** Read a handwritten multi-digit number and speak/display it as
   words.
2. **Data:** MNIST, 70,000 labeled images, and the 56,000/14,000 split.
3. **Model:** Explain pixels as inputs, the 128-neuron hidden layer, and ten
   digit classes.
4. **Image pipeline:** Show grayscale, thresholding, contour boxes, and
   left-to-right digit order.
5. **Output:** Demonstrate how digit predictions become a whole number in
   words, with confidence and warnings.
6. **Evaluation and limits:** Share the MNIST test result, explain domain shift,
   and show likely failure cases.
7. **Next steps:** Real handwriting data, better segmentation, and a CNN
   comparison.

## A short closing statement

> This project connects machine learning with practical computer vision. The
> neural network recognizes digit shapes, while OpenCV prepares and separates
> the digits from an image. The main lesson is that model accuracy depends not
> only on the classifier, but also on data quality, image preprocessing,
> segmentation, and testing on inputs that resemble real use.
