# Face Mask Detection System

A Streamlit web application for detecting face masks in images using YOLOv8 deep learning model.

## Features

- **Image Upload Detection**: Upload images and detect face masks
- **Real-time Statistics**: Track detection metrics and compliance rates
- **Configurable Parameters**: Adjust confidence thresholds, IOU, and display options
- **Results Export**: Save detection results and annotated images
- **Analytics Dashboard**: Visualize detection statistics with charts

## Installation

1. Clone or download this repository
2. Install required dependencies:

```bash
pip install -r requirements.txt
```

## Requirements

- Python 3.8+
- YOLOv8 model files in `train/weights/` directory
- Webcam (optional, for real-time detection)

## Model Files

The application expects YOLO model files in the following structure:
```
train/
└── weights/
    ├── best.pt    # Best model weights
    └── last.pt    # Last training weights
```

## Usage

1. Start the Streamlit application:

```bash
streamlit run app.py
```

2. Open your browser and navigate to the provided URL (usually `http://localhost:8501`)

3. Use the application:

   - **Image Detection Tab**: Upload images and detect masks
   - **Real-time Detection Tab**: Webcam-based detection (requires setup)
   - **Statistics Tab**: View detection analytics and history
   - **Instructions Tab**: User guide and troubleshooting

## Configuration

### Sidebar Settings

- **Model Selection**: Choose between best.pt or last.pt
- **Confidence Threshold**: Minimum confidence score (0.0-1.0)
- **IOU Threshold**: Intersection Over Union threshold for NMS
- **Display Options**: Show/hide labels, confidence, bounding boxes
- **Color Settings**: Customize mask and no-mask colors

### Detection Parameters

- **Confidence**: Higher values = fewer but more certain detections
- **IOU**: Controls overlap handling between detections
- **Show Labels**: Display class names on detected objects
- **Show Confidence**: Display confidence scores on detections

## Output

- Annotated images with bounding boxes
- Detection statistics and metrics
- CSV export of detection data
- Visual analytics and charts

## Troubleshooting

### Common Issues

1. **Model not found**: Ensure `train/weights/` contains `.pt` files
2. **No detections**: Lower the confidence threshold
3. **Poor accuracy**: Check image quality and lighting conditions
4. **Slow performance**: Reduce image size or use GPU acceleration

### Dependencies Issues

If you encounter dependency issues:

```bash
# Create a virtual environment
python -m venv venv

# Activate virtual environment
# On Windows:
venv\Scripts\activate
# On macOS/Linux:
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

## Project Structure

```
.
├── app.py              # Main Streamlit application
├── requirements.txt    # Python dependencies
├── README.md          # This file
└── train/
    └── weights/
        ├── best.pt    # Best model weights
        └── last.pt    # Last training weights
```

## License

This project is for educational and demonstration purposes.

## Acknowledgments

- Built with [Streamlit](https://streamlit.io/)
- Uses [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics)
- Computer vision with [OpenCV](https://opencv.org/)

## Support

For issues or questions:
1. Check the console output for error messages
2. Verify model files exist in the correct location
3. Ensure all dependencies are properly installed
4. Check image formats and sizes

---

**Note**: This application requires proper model training and validation for accurate results. Ensure your YOLO model is trained on appropriate mask detection datasets.