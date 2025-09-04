import mss
import mss.tools
import numpy as np
import cv2
import time
from typing import Tuple, Dict, List, Optional


class ScreenCapture:
    """Class for capturing and analyzing screen regions"""
    
    def __init__(self):
        """Initialize the screen capture with default values"""
        self.sct = None
        self.monitor = None
        self.fps = 0
        self.last_time = time.time()
        self.frame_count = 0
        self.color_ranges = []
        self.detection_active = False
        self.detection_zones = []
        
    def set_monitor(self, left: int, top: int, width: int, height: int):
        """Set the screen region to capture"""
        self.monitor = {"left": left, "top": top, "width": width, "height": height}
        
    def add_detection_zone(self, x: int, y: int, width: int, height: int, name: str = "Zone"):
        """Add a smaller detection zone within the monitor region"""
        zone = {
            "x": x, 
            "y": y, 
            "width": width, 
            "height": height,
            "name": name
        }
        self.detection_zones.append(zone)
        return len(self.detection_zones) - 1  # Return the index of the added zone
        
    def clear_detection_zones(self):
        """Clear all detection zones"""
        self.detection_zones = []
        
    def add_color_range(self, name: str, lower_hsv: Tuple[int, int, int], upper_hsv: Tuple[int, int, int]):
        """Add a color range to detect in HSV format"""
        self.color_ranges.append({
            "name": name,
            "lower_hsv": np.array(lower_hsv),
            "upper_hsv": np.array(upper_hsv)
        })
        return len(self.color_ranges) - 1  # Return the index of the added color range
        
    def capture_frame(self) -> Optional[np.ndarray]:
        """Capture a frame from the specified monitor region"""
        if not self.monitor:
            return None
            
        try:
            # Create a new instance each time to avoid thread issues
            with mss.mss() as sct:
                screenshot = sct.grab(self.monitor)
                img = np.array(screenshot)
                
                # Convert to BGR (OpenCV format) from BGRA
                img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
                
                # Calculate FPS
                self.frame_count += 1
                if self.frame_count >= 10:
                    current_time = time.time()
                    self.fps = self.frame_count / (current_time - self.last_time)
                    self.last_time = current_time
                    self.frame_count = 0
                    
                return img
        except Exception as e:
            print(f"Error capturing screen: {str(e)}")
            # Return a black frame as fallback
            return np.zeros((
                self.monitor.get("height", 100), 
                self.monitor.get("width", 100), 
                3), dtype=np.uint8)
        
    def analyze_frame(self, frame: np.ndarray) -> Dict:
        """Analyze the frame for color detection in each zone"""
        results = {
            "fps": self.fps,
            "zones": [],
            "timestamp": time.time()
        }
        
        if not self.detection_active or not self.color_ranges:
            return results
            
        # Convert to HSV for better color detection
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        
        # If no zones defined, use the entire frame
        if not self.detection_zones:
            self._analyze_entire_frame(frame, hsv, results)
        else:
            self._analyze_zones(frame, hsv, results)
            
        return results
    
    def _analyze_entire_frame(self, frame: np.ndarray, hsv: np.ndarray, results: Dict):
        """Analyze the entire frame for color detection"""
        zone_result = {
            "name": "Full Frame",
            "detections": []
        }
        
        for color_range in self.color_ranges:
            mask = cv2.inRange(hsv, color_range["lower_hsv"], color_range["upper_hsv"])
            detected_pixels = cv2.countNonZero(mask)
            percentage = (detected_pixels / (frame.shape[0] * frame.shape[1])) * 100
            
            # Calculate center of the largest contour if any detected
            center_x, center_y = None, None
            if detected_pixels > 0:
                contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                if contours:
                    largest_contour = max(contours, key=cv2.contourArea)
                    M = cv2.moments(largest_contour)
                    if M["m00"] != 0:
                        center_x = int(M["m10"] / M["m00"])
                        center_y = int(M["m01"] / M["m00"])
            
            zone_result["detections"].append({
                "color_name": color_range["name"],
                "detected_pixels": detected_pixels,
                "percentage": percentage,
                "center_x": center_x,
                "center_y": center_y
            })
            
        results["zones"].append(zone_result)
    
    def _analyze_zones(self, frame: np.ndarray, hsv: np.ndarray, results: Dict):
        """Analyze each defined zone for color detection"""
        for zone in self.detection_zones:
            x, y, w, h = zone["x"], zone["y"], zone["width"], zone["height"]
            
            # Ensure zone is within frame bounds
            if x >= frame.shape[1] or y >= frame.shape[0]:
                continue
                
            # Adjust width/height if zone extends beyond frame
            w = min(w, frame.shape[1] - x)
            h = min(h, frame.shape[0] - y)
            
            zone_hsv = hsv[y:y+h, x:x+w]
            zone_result = {
                "name": zone["name"],
                "detections": []
            }
            
            for color_range in self.color_ranges:
                mask = cv2.inRange(zone_hsv, color_range["lower_hsv"], color_range["upper_hsv"])
                detected_pixels = cv2.countNonZero(mask)
                percentage = (detected_pixels / (w * h)) * 100
                
                # Calculate center of the largest contour if any detected
                center_x, center_y = None, None
                if detected_pixels > 0:
                    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                    if contours:
                        largest_contour = max(contours, key=cv2.contourArea)
                        M = cv2.moments(largest_contour)
                        if M["m00"] != 0:
                            center_x = int(M["m10"] / M["m00"]) + x
                            center_y = int(M["m01"] / M["m00"]) + y
                
                zone_result["detections"].append({
                    "color_name": color_range["name"],
                    "detected_pixels": detected_pixels,
                    "percentage": percentage,
                    "center_x": center_x,
                    "center_y": center_y
                })
                
            results["zones"].append(zone_result)
    
    def toggle_detection(self, active: bool = None):
        """Toggle or set the detection state"""
        if active is None:
            self.detection_active = not self.detection_active
        else:
            self.detection_active = active
        return self.detection_active 