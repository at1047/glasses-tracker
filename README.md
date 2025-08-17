# Sunglasses Tracker with Position and Rotation Detection

A real-time computer vision pipeline in Python for tracking sunglasses with dots to determine position and rotation. This project provides both basic and advanced tracking capabilities using different detection methods.

## Features

- **Real-time tracking** of sunglasses with position (x, y) coordinates
- **Rotation detection** based on dot positions on the sunglasses
- **Multiple detection methods**: MediaPipe face detection, YOLO object detection
- **Advanced dot detection**: Color-based detection, template matching
- **Temporal smoothing** for stable tracking
- **Interactive calibration tool** for parameter tuning
- **Data logging** and export capabilities
- **High-performance** processing with OpenCV optimization

## Requirements

- Python 3.8+
- Webcam or video input device
- Sunglasses with colored dots (red, blue, green recommended)

## Installation

### macOS (Recommended)

1. **Clone the repository:**
   ```bash
   git clone <repository-url>
   cd glasses-tracker
   ```

2. **Run the macOS setup script:**
   ```bash
   # Make the script executable
   chmod +x setup_macos.sh
   
   # Run the setup script
   ./setup_macos.sh
   
   # Or use the Python version
   python setup_macos.py
   ```

   This script will:
   - Install OpenCV, NumPy, and MediaPipe from conda-forge
   - Install missing system libraries (libvorbis, libogg, ffmpeg)
   - Install remaining Python packages
   - Test the installation

### Alternative Manual Installation

1. **Clone the repository:**
   ```bash
   git clone <repository-url>
   cd glasses-tracker
   ```

2. **Install core dependencies via conda-forge:**
   ```bash
   conda install -c conda-forge opencv numpy mediapipe libvorbis libogg ffmpeg
   ```

3. **Install remaining Python packages:**
   ```bash
   pip install -r requirements.txt
   ```

4. **Download YOLO model (for advanced tracker):**
   ```bash
   # The advanced tracker will automatically download YOLOv8n if not present
   # Or manually download from: https://github.com/ultralytics/ultralytics
   ```

## Usage

### Basic Sunglasses Tracker

Run the basic tracker using MediaPipe face detection:

```bash
python sunglasses_tracker.py
```

**Controls:**
- `q` - Quit the tracker
- `s` - Save current frame as image

### Advanced Sunglasses Tracker

Run the advanced tracker with YOLO detection:

```bash
python advanced_sunglasses_tracker.py
```

**Controls:**
- `q` - Quit the tracker
- `s` - Save current frame as image
- `d` - Save tracking data to JSON file

### Calibration Tool

Use the interactive calibration tool to tune detection parameters:

```bash
python calibration_tool.py
```

**Controls:**
- `q` - Quit calibration
- `s` - Save current settings
- `l` - Load saved settings

## How It Works

### 1. Face/Person Detection
- **Basic tracker**: Uses MediaPipe face detection to locate the face region
- **Advanced tracker**: Uses YOLO to detect person and focus on head region

### 2. Sunglasses Region Detection
- Focuses on the upper portion of the detected face/head
- Applies color filtering to identify dark regions (sunglasses)

### 3. Dot Detection
- **Color-based detection**: Identifies colored dots using HSV color space
- **Template matching**: Detects circular patterns for additional dot detection
- **Contour analysis**: Filters dots by size and shape

### 4. Position and Rotation Calculation
- **Position**: Center point of the detected sunglasses region
- **Rotation**: Calculated from the angle between detected dots
- **Smoothing**: Temporal filtering for stable measurements

## Configuration

### Basic Parameters

```python
# Dot detection parameters
min_dot_area = 50      # Minimum dot size in pixels
max_dot_area = 500     # Maximum dot size in pixels
smoothing_factor = 0.7 # Temporal smoothing (0-1)

# Color thresholds (HSV)
red_lower = [0, 100, 100]
red_upper = [10, 255, 255]
blue_lower = [100, 100, 100]
blue_upper = [130, 255, 255]
green_lower = [40, 100, 100]
green_upper = [80, 255, 255]
```

### Advanced Parameters

```python
# YOLO model settings
model_path = "yolov8n.pt"  # YOLO model file
detection_confidence = 0.5  # Minimum detection confidence

# Template matching
template_size = 20          # Template size for dot detection
matching_threshold = 0.6    # Template matching threshold
```

## Output Data

The tracker provides real-time information including:

- **Position**: (x, y) coordinates of sunglasses center
- **Rotation**: Angle in degrees (0-360°)
- **Confidence**: Detection confidence score (0-1)
- **Bounding box**: Region coordinates (x, y, w, h)
- **Dot count**: Number of detected dots

### Data Export

Tracking data can be exported to JSON format:

```json
{
  "timestamp": "20241201_143022",
  "position": {"x": 320.5, "y": 240.2},
  "rotation": 45.3,
  "confidence": 0.85,
  "bounding_box": [200, 150, 240, 180],
  "dots_count": 3
}
```

## Performance Optimization

### Camera Settings
```python
# Optimize camera for performance
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
cap.set(cv2.CAP_PROP_FPS, 30)
```

### Processing Optimization
- Use smaller frame sizes for faster processing
- Adjust detection confidence thresholds
- Limit tracking history size
- Use appropriate morphological kernel sizes

## Troubleshooting

### Common Issues

1. **OpenCV Library Error (macOS):**
   ```
   Library not loaded: @rpath/libvorbis.0.4.9.dylib
   ```
   **Solution:** Use the macOS setup script:
   ```bash
   ./setup_macos.sh
   # or
   python setup_macos.py
   ```
   
   **Alternative:** Install manually via conda-forge:
   ```bash
   conda install -c conda-forge opencv numpy mediapipe libvorbis libogg ffmpeg
   ```

2. **No sunglasses detected:**
   - Check lighting conditions
   - Adjust color thresholds in calibration tool
   - Ensure face is clearly visible

3. **Poor dot detection:**
   - Use high-contrast colored dots
   - Adjust dot size parameters
   - Check for lighting reflections

4. **Low FPS:**
   - Reduce frame resolution
   - Use lighter YOLO model (yolov8n instead of yolov8l)
   - Close other applications

5. **Unstable tracking:**
   - Increase smoothing factor
   - Improve lighting conditions
   - Use more dots for better rotation calculation

### Performance Tips

- **Hardware**: Use GPU acceleration if available
- **Lighting**: Ensure consistent, even lighting
- **Camera**: Use high-quality webcam with good resolution
- **Background**: Minimize cluttered backgrounds

## Customization

### Adding New Detection Methods

```python
class CustomDotDetector:
    def detect_dots(self, frame, region):
        # Implement custom detection logic
        pass
```

### Modifying Color Detection

```python
# Add new color ranges
custom_colors = {
    'yellow': ([20, 100, 100], [30, 255, 255]),
    'purple': ([130, 100, 100], [170, 255, 255])
}
```

### Extending Tracking Data

```python
@dataclass
class ExtendedSunglassesPose(SunglassesPose):
    velocity: Tuple[float, float] = (0.0, 0.0)
    acceleration: float = 0.0
    tracking_quality: float = 1.0
```

## Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests if applicable
5. Submit a pull request

## License

This project is licensed under the MIT License - see the LICENSE file for details.

## Acknowledgments

- OpenCV for computer vision capabilities
- MediaPipe for face detection
- Ultralytics for YOLO implementation
- NumPy for numerical operations

## Support

For issues and questions:
1. Check the troubleshooting section
2. Review existing issues
3. Create a new issue with detailed information
4. Include system information and error logs

## Future Enhancements

- [ ] Multi-object tracking support
- [ ] 3D pose estimation
- [ ] Machine learning-based dot detection
- [ ] Web interface for remote monitoring
- [ ] Integration with AR/VR applications
- [ ] Real-time data streaming
- [ ] Mobile device support