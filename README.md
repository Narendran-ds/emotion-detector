# IVA - Emotion Detector

A real-time facial emotion detection application that uses your webcam to identify emotions using deep learning.

## Demo

The app detects faces in real time and overlays the predicted emotion with a bounding box.

**Detectable Emotions:** Angry, Disgusting, Fearful, Happy, Sad, Surprising, Neutral, Contempt

## Project Structure

```
IVA/
└── emotion_detector/
    ├── main.py
    ├── requirements.txt
    └── models/
        ├── emotion_model.h5          # Pre-trained Keras model (download separately)
        └── haarcascade_frontalface_default.xml
```

## Requirements

- Python 3.8+
- Webcam

## Installation

1. **Clone the repository**
   ```bash
   git clone https://github.com/your-username/IVA.git
   cd IVA/emotion_detector
   ```

2. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

3. **Download the model**

   The `emotion_model.h5` file is not included in this repo due to its size.
   Download it and place it in the `models/` directory.

## Usage

```bash
cd emotion_detector
python main.py
```

Press **`q`** to quit the webcam feed.

## Tech Stack

- [OpenCV](https://opencv.org/) — face detection & video capture
- [TensorFlow / Keras](https://www.tensorflow.org/) — emotion classification model
- [NumPy](https://numpy.org/) — image array processing