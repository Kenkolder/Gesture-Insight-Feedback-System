# Hand Gesture Feedback System

A real-time webcam application that recognizes hand gestures and uses them to categorize software feedback. Show a gesture to the camera, see the matching feedback category on screen, and press the spacebar to submit it.

## Overview

Collecting feedback about a software product usually means typing forms or filling out surveys. This project explores a hands-free alternative: each of five hand gestures maps to a common category of software issue, so a tester can flag a problem without touching the keyboard.

## Features

- **Real-time hand tracking** using MediaPipe Hands, with landmarks drawn on the live video feed
- **Five-gesture classifier** built with a small Keras neural network
- **Confidence threshold** (0.7) so uncertain predictions show as "Gesture not valid" instead of a wrong category
- **Spacebar submission** that records the current gesture as submitted feedback
- **Tkinter GUI** with a reference list of each feedback category and its common examples
- **Full retraining pipeline** for collecting your own gesture data and training a new model

## How It Works

1. MediaPipe Hands detects a single hand in each webcam frame and returns 21 landmarks, each with x, y, and z coordinates (63 values in total).
2. The flattened landmarks are passed to a neural network with two hidden layers (128 and 64 units, ReLU) and a 5-way softmax output.
3. If the top prediction exceeds the confidence threshold, the app shows the mapped feedback category.
4. Pressing the spacebar logs the current category as submitted feedback.

## Gesture Mapping

| Gesture   | Feedback Category          |
|-----------|----------------------------|
| `okay`    | GUI/UX Issues              |
| `peace`   | Security Vulnerabilities   |
| `call_me` | Performance Bottlenecks    |
| `fist`    | Compatibility Issues       |
| `smile`   | Functionality Bugs         |

## Tech Stack

- Python
- [OpenCV](https://opencv.org/) for webcam capture and image handling
- [MediaPipe](https://developers.google.com/mediapipe) for hand landmark detection
- [TensorFlow / Keras](https://www.tensorflow.org/) for the classifier
- [scikit-learn](https://scikit-learn.org/) for train/test splitting
- NumPy, Pillow, and Tkinter

## Project Structure

```
Gesture-Insight-Feedback-System/
├── app.py                    # Main GUI application
├── datacollection1.py        # Capture training images from webcam
├── preprocess3.py            # Extract landmarks into .npy arrays
├── trainmodel2.py            # Train and save the classifier
├── hand_gesture_model.h5     # Pre-trained model used by app.py
├── hand_gesture_data.npy     # Preprocessed landmark data
├── hand_gesture_labels.npy   # Labels for the landmark data
├── requirements.txt          # Python dependencies
├── .gitignore
├── LICENSE
└── README.md
```

## Installation

**Prerequisites:** Python 3.8 or newer, a working webcam.

```bash
git clone https://github.com/Kenkolder/Gesture-Insight-Feedback-System.git
cd Gesture-Insight-Feedback-System
python -m venv venv
source venv/bin/activate        # On Windows: venv\Scripts\activate
pip install -r requirements.txt
```

## Usage

Run the application:

```bash
python app.py
```

1. Click **Start Detection**.
2. Hold one of the five gestures in front of the camera.
3. Read the **FEEDBACK** label to confirm the category.
4. Press the **Spacebar** to submit it. The submitted feedback appears in the black bar.
5. Click **Quit** to exit.

> Note: `app.py` loads `hand_gesture_model.h5` from the current directory, so run it from the project folder.

## Training Your Own Model

Use these steps to add gestures or retrain on your own hands:

1. **Collect images.** Run `python datacollection1.py`. Change `gesture_id` in the script to select which gesture you're recording, then press `c` to capture a frame and `q` to quit. Images are saved to `data/<gesture>/`.
2. **Extract landmarks.** Run `python preprocess3.py` to create `hand_gesture_data.npy` and `hand_gesture_labels.npy`.
3. **Train the model.** Run `python trainmodel2.py`. This saves `hand_gesture_model.h5`, which `app.py` loads.

The `data/` folder is not included in the repository, so you'll need to collect your own images before training.

## Known Limitations

- Only one hand is tracked at a time.
- The app is sized to a full-screen MacBook display, so layout may look different on other screens.
- Gesture labels are generic. You can change the feedback categories and gestures by editing `gesture_map` in `app.py` and the `gestures` lists in the data scripts.

## Contributing

Contributions are welcome. Please open an issue to discuss significant changes before submitting a pull request.

## License

This project is licensed under the MIT License. See [LICENSE](LICENSE) for details.

## Author

Kenkolder
