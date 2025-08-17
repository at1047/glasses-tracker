#!/usr/bin/env python3
"""
Sunglasses Tracker with Position and Rotation Detection
Real-time computer vision pipeline for tracking sunglasses with dots
"""

import cv2
import numpy as np
import mediapipe as mp
from typing import Tuple, Optional, List
import time
from dataclasses import dataclass
import math

@dataclass
class SunglassesPose:
    """Data class to store sunglasses pose information"""
    center_x: float
    center_y: float
    rotation_angle: float
    confidence: float
    bounding_box: Tuple[int, int, int, int]  # x, y, w, h
    dots: List[Tuple[int, int]]  # List of detected dot positions

class SunglassesDetector:
    """Detects sunglasses in images using MediaPipe face detection and custom filtering"""
    
    def __init__(self):
        self.mp_face_detection = mp.solutions.face_detection
        self.mp_drawing = mp.solutions.drawing_utils
        self.face_detection = self.mp_face_detection.FaceDetection(
            model_selection=1, min_detection_confidence=0.5
        )
        
        # Color ranges for detecting dark sunglasses
        self.lower_black = np.array([0, 0, 0])
        self.upper_black = np.array([180, 255, 30])
        
    def detect_sunglasses_region(self, frame: np.ndarray) -> Optional[Tuple[int, int, int, int]]:
        """Detect potential sunglasses region using face detection and color filtering"""
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.face_detection.process(rgb_frame)
        
        if not results.detections:
            return None
            
        # Get the first detected face
        detection = results.detections[0]
        bbox = detection.location_data.relative_bounding_box
        
        h, w, _ = frame.shape
        x = int(bbox.xmin * w)
        y = int(bbox.ymin * h)
        width = int(bbox.width * w)
        height = int(bbox.height * h)
        
        # Focus on upper part of face (where sunglasses typically are)
        eye_region_height = int(height * 0.4)
        eye_region_y = y + int(height * 0.2)
        
        return (x, eye_region_y, width, eye_region_height)
    
    def filter_dark_regions(self, frame: np.ndarray, region: Tuple[int, int, int, int]) -> np.ndarray:
        """Filter dark regions that could be sunglasses"""
        x, y, w, h = region
        roi = frame[y:y+h, x:x+w]
        
        # Convert to HSV for better color filtering
        hsv_roi = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        
        # Create mask for dark regions
        mask = cv2.inRange(hsv_roi, self.lower_black, self.upper_black)
        
        # Apply morphological operations to clean up the mask
        kernel = np.ones((5, 5), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        
        return mask

class DotDetector:
    """Detects dots on sunglasses for rotation tracking"""
    
    def __init__(self):
        self.min_dot_area = 50
        self.max_dot_area = 500
        
    def detect_dots(self, frame: np.ndarray, mask: np.ndarray) -> List[Tuple[int, int]]:
        """Detect dots in the sunglasses region"""
        # Find contours in the mask
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        dots = []
        for contour in contours:
            area = cv2.contourArea(contour)
            if self.min_dot_area < area < self.max_dot_area:
                # Calculate centroid of the contour
                M = cv2.moments(contour)
                if M["m00"] != 0:
                    cx = int(M["m10"] / M["m00"])
                    cy = int(M["m01"] / M["m00"])
                    dots.append((cx, cy))
        
        return dots
    
    def calculate_rotation(self, dots: List[Tuple[int, int]]) -> float:
        """Calculate rotation angle from dot positions"""
        if len(dots) < 2:
            return 0.0
        
        # Use first two dots to calculate rotation
        dot1, dot2 = dots[0], dots[1]
        dx = dot2[0] - dot1[0]
        dy = dot2[1] - dot1[1]
        
        # Calculate angle in radians and convert to degrees
        angle = math.atan2(dy, dx) * 180 / math.pi
        
        # Normalize to 0-360 degrees
        if angle < 0:
            angle += 360
            
        return angle

class SunglassesTracker:
    """Main class for tracking sunglasses with position and rotation"""
    
    def __init__(self):
        self.detector = SunglassesDetector()
        self.dot_detector = DotDetector()
        self.prev_pose = None
        self.smoothing_factor = 0.7
        
    def track_sunglasses(self, frame: np.ndarray) -> Optional[SunglassesPose]:
        """Track sunglasses and return pose information"""
        # Detect sunglasses region
        region = self.detector.detect_sunglasses_region(frame)
        if region is None:
            return None
            
        x, y, w, h = region
        
        # Filter dark regions
        mask = self.detector.filter_dark_regions(frame, region)
        
        # Detect dots
        dots = self.dot_detector.detect_dots(frame, mask)
        
        if len(dots) < 2:
            return None
            
        # Calculate center position
        center_x = x + w // 2
        center_y = y + h // 2
        
        # Calculate rotation
        rotation = self.dot_detector.calculate_rotation(dots)
        
        # Apply temporal smoothing
        if self.prev_pose is not None:
            rotation = (self.smoothing_factor * self.prev_pose.rotation_angle + 
                       (1 - self.smoothing_factor) * rotation)
        
        # Calculate confidence based on number of dots and region size
        confidence = min(1.0, len(dots) / 4.0)
        
        pose = SunglassesPose(
            center_x=center_x,
            center_y=center_y,
            rotation_angle=rotation,
            confidence=confidence,
            bounding_box=(x, y, w, h),
            dots=dots
        )
        
        self.prev_pose = pose
        return pose
    
    def draw_tracking_info(self, frame: np.ndarray, pose: SunglassesPose):
        """Draw tracking information on the frame"""
        x, y, w, h = pose.bounding_box
        
        # Draw bounding box
        cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
        
        # Draw center point
        cv2.circle(frame, (pose.center_x, pose.center_y), 5, (0, 0, 255), -1)
        
        # Draw dots
        for dot in pose.dots:
            dot_x, dot_y = dot
            cv2.circle(frame, (x + dot_x, y + dot_y), 3, (255, 0, 0), -1)
        
        # Draw rotation indicator
        end_x = pose.center_x + int(50 * math.cos(math.radians(pose.rotation_angle)))
        end_y = pose.center_y + int(50 * math.sin(math.radians(pose.rotation_angle)))
        cv2.arrowedLine(frame, (pose.center_x, pose.center_y), (end_x, end_y), (255, 255, 0), 3)
        
        # Draw text information
        text_y = y - 10 if y > 30 else y + h + 30
        cv2.putText(frame, f"Rotation: {pose.rotation_angle:.1f}°", 
                    (x, text_y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.putText(frame, f"Confidence: {pose.confidence:.2f}", 
                    (x, text_y + 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

def main():
    """Main function to run the sunglasses tracker"""

    mp_face_mesh = mp.solutions.face_mesh
    face_mesh = mp_face_mesh.FaceMesh(min_detection_confidence=0.5, min_tracking_confidence=0.5)

    mp_drawing = mp.solutions.drawing_utils
    drawing_spec = mp_drawing.DrawingSpec(thickness=1, circle_radius=1)

    # Initialize video capture
    cap = cv2.VideoCapture(1)
    
    if not cap.isOpened():
        print("Error: Could not open video capture device")
        return
    
    # Set camera properties for better performance
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_FPS, 30)
    
    # Initialize tracker
    # tracker = SunglassesTracker()
    
    print("Sunglasses Tracker Started")
    print("Press 'q' to quit, 's' to save frame")
    
    frame_count = 0
    start_time = time.time()
    
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("Error: Could not read frame")
                break
            
            # Flip frame horizontally for mirror effect
            frame = cv2.flip(frame, 1)

            start_time = time.time()

            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frame_rgb.flags.writeable = False
            results = face_mesh.process(frame_rgb)

            frame = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)
            img_h, img_w, img_c = frame.shape
            face_3d = []
            face_2d = []

            if results.multi_face_landmarks:
                for face_landmarks in results.multi_face_landmarks:
                    for idx, lm in enumerate(face_landmarks.landmark):
                        if idx == 33 or idx == 263 or idx == 1 or idx == 61 or idx == 291 or idx == 199:
                            if idx == 1:
                                nose_2d = (lm.x * img_w, lm.y * img_h)
                                nose_3d = (lm.x * img_w, lm.y * img_h, lm.z * 3000)

                            x, y = int(lm.x * img_w), int(lm.y * img_h)
                            face_2d.append([x, y])
                            face_3d.append([x, y, lm.z])

                    face_2d = np.array(face_2d, dtype=np.float64)
                    face_3d = np.array(face_3d, dtype=np.float64)

                    focal_length = 1 * img_w
                    cam_matrix = np.array([[focal_length, 0, img_w/2],
                                           [0, focal_length, img_h/2],
                                           [0, 0, 1]])
                    
                    dist_matrix = np.zeros((4, 1))

                    # Solve PnP
                    success, rot_vec, trans_vec = cv2.solvePnP(face_3d, face_2d, cam_matrix, dist_matrix)

                    # Get rotation matrix
                    rmat, jac = cv2.Rodrigues(rot_vec)

                    # Get angles
                    angles, mtxR, mtxQ, Qx, Qy, Qz = cv2.RQDecomp3x3(rmat)
                    x = angles[0] * 360
                    y = angles[1] * 360
                    z = angles[2] * 360

                    nose_3d_projection, jacobian = cv2.projectPoints(nose_3d, rot_vec, trans_vec, cam_matrix, dist_matrix)
                    p1 = (int(nose_2d[0]), int(nose_2d[1]))
                    p2 = (int(nose_3d_projection[0][0][0]), int(nose_3d_projection[0][0][1]))

                    cv2.line(frame, p1, p2, (255, 0, 0), 2)
                    
                    # cv2.putText(frame, f"X: {x:.2f} Y: {y:.2f} Z: {z:.2f}", (20, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                    # Draw angles
                    # cv2.putText(frame, f"X: {x:.2f} Y: {y:.2f} Z: {z:.2f}", (20, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

            # if results.multi_face_landmarks:
            #     for face_landmarks in results.multi_face_landmarks:
            #         mp_drawing.draw_landmarks(frame, face_landmarks, mp_face_mesh.FACEMESH_CONTOURS, drawing_spec)

            
            # Track sunglasses
            # pose = tracker.track_sunglasses(frame)
            
            # if pose is not None:
            #     # Draw tracking information
            #     tracker.draw_tracking_info(frame, pose)
                
            #     # Print pose information
            #     print(f"\rPosition: ({pose.center_x}, {pose.center_y}) | "
            #           f"Rotation: {pose.rotation_angle:.1f}° | "
            #           f"Confidence: {pose.confidence:.2f}", end="")
            
            # Calculate and display FPS
            frame_count += 1
            if frame_count % 30 == 0:
                elapsed_time = time.time() - start_time
                fps = frame_count / elapsed_time
                cv2.putText(frame, f"FPS: {fps:.1f}", (10, 30), 
                           cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            
            # Draw face mesh
            if results.multi_face_landmarks:
                for face_landmarks in results.multi_face_landmarks:
                    mp_drawing.draw_landmarks(frame, face_landmarks, mp_face_mesh.FACEMESH_CONTOURS, drawing_spec, drawing_spec)

    #         # Display the frame
            cv2.imshow('Sunglasses Tracker', frame)
            
            # Handle key presses
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
    #         elif key == ord('s'):
    #             timestamp = time.strftime("%Y%m%d_%H%M%S")
    #             filename = f"sunglasses_track_{timestamp}.jpg"
    #             cv2.imwrite(filename, frame)
    #             print(f"\nFrame saved as {filename}")
    
    except KeyboardInterrupt:
        print("\nTracker stopped by user")
    
    finally:
        # Clean up
        cap.release()
        cv2.destroyAllWindows()
        print("\nSunglasses tracker stopped")

if __name__ == "__main__":
    main()
