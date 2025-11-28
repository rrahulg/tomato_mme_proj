# Tomato Ripeness Detection

Real-time tomato ripeness detection using a TensorFlow Lite YOLOv8 model. This project uses your webcam to detect and classify tomatoes as either "Ripe" (green) or "Unripe" (red) in real-time.

## Prerequisites

- **Python 3.11** (required for TensorFlow compatibility on Windows)
- **UV** package manager ([installation guide](https://docs.astral.sh/uv/getting-started/installation/))
- **Webcam** (built-in or USB)
- **Windows** (tested on Windows, should work on other platforms with minor adjustments)

## Setup Instructions

### 1. Install UV Package Manager

If you don't have UV installed, follow the [official installation guide](https://docs.astral.sh/uv/getting-started/installation/).

For Windows (PowerShell):
```powershell
powershell -c "irm https://astral.sh/uv/install.ps1 | iex"
```

### 2. Clone or Download This Project

Download this project folder to your local machine. Ensure you have the following files:
- `detect.py` - Main detection script
- `best_float16.tflite` - TensorFlow Lite model
- `pyproject.toml` - Project dependencies
- `README.md` - This file

### 3. Initialize the UV Environment

Open a terminal in the project directory and run:

```bash
uv sync
```

This will:
- Create a virtual environment with Python 3.11
- Install all required dependencies (`opencv-python`, `tensorflow`, `numpy`)

### 4. Run the Detection Script

```bash
uv run detect.py
```

The script will:
- Open your webcam
- Display a live video feed with bounding boxes around detected tomatoes
- Show "Ripe" (green box) or "Unripe" (red box) labels with confidence scores

**To quit**: Press `q` on your keyboard while the video window is active.

## Project Structure

```
mukesh/
├── detect.py              # Main detection script
├── best_float16.tflite    # YOLOv8 TFLite model
├── pyproject.toml         # Project configuration and dependencies
└── README.md              # This file
```

## How It Works

1. **Preprocessing**: The webcam frame is resized to 640×640, converted from BGR to RGB, and normalized to 0-1 range.
2. **Inference**: The TensorFlow Lite model processes the frame and outputs predictions in YOLOv8 format (8400 detections with 6 values each: x, y, w, h, class0_score, class1_score).
3. **Post-processing**: 
   - Predictions are transposed and parsed
   - Bounding box coordinates are scaled to the original frame size
   - Non-Max Suppression (NMS) filters overlapping detections
4. **Visualization**: Bounding boxes and labels are drawn on the frame and displayed.

## Troubleshooting

### No detections appearing
- Ensure you have tomatoes visible in the camera frame
- Check that the lighting is adequate
- The model expects tomatoes to be clearly visible

### Webcam not found
- Ensure your webcam is connected and not being used by another application
- Try changing the camera index in `detect.py`: `cv2.VideoCapture(1)` instead of `cv2.VideoCapture(0)`

### TensorFlow warnings
- The warnings about `oneDNN` and `LiteRT` are informational and can be ignored
- To suppress them, set the environment variable: `TF_ENABLE_ONEDNN_OPTS=0`

## Dependencies

- `opencv-python` - For camera access and image processing
- `tensorflow` - For TensorFlow Lite model inference
- `numpy` - For numerical operations

All dependencies are managed via `pyproject.toml` and installed automatically with `uv sync`.

---

## LLM Setup Assistant Prompt

If you're using an AI coding assistant (like GitHub Copilot, Claude, or ChatGPT with IDE integration), you can use this prompt to get help setting up the project:

```
I have a tomato ripeness detection project that uses TensorFlow Lite and OpenCV. 

Project structure:
- detect.py: Main detection script
- best_float16.tflite: YOLOv8 model
- pyproject.toml: Dependencies (opencv-python, tensorflow, numpy)

Requirements:
- Python 3.11 (required for TensorFlow on Windows)
- UV package manager for environment management

Please help me:
1. Verify that UV is installed on my system
2. Initialize the UV environment with Python 3.11
3. Install all dependencies from pyproject.toml
4. Run the detect.py script
5. Troubleshoot any issues that arise

The script should open my webcam and display real-time tomato detection with bounding boxes. Press 'q' to quit.

Key technical details:
- Model input: 640×640 RGB images, normalized to 0-1
- Model output: (1, 6, 8400) YOLOv8 format
- Post-processing: Transpose, NMS, adaptive coordinate scaling
- Classes: 0=Ripe (green), 1=Unripe (red)
```

This prompt provides the AI assistant with all the context needed to help you set up and run the project successfully.