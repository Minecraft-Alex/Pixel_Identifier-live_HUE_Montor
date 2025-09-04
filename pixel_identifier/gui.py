import sys
import os
import json
import time
from typing import Dict, List, Tuple, Optional
import numpy as np
import cv2
from PyQt5.QtWidgets import (QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, 
                             QPushButton, QLabel, QSlider, QComboBox, QCheckBox,
                             QTabWidget, QGroupBox, QSpinBox, QLineEdit, QFileDialog,
                             QMessageBox, QGridLayout, QSizePolicy, QColorDialog)
from PyQt5.QtCore import Qt, QTimer, QThread, pyqtSignal, QPoint, QRect, QSettings
from PyQt5.QtGui import QPixmap, QImage, QPainter, QPen, QColor, QIcon

import keyboard
from pixel_identifier.screen_capture import ScreenCapture


class DetectionThread(QThread):
    """Thread for running the detection process"""
    update_signal = pyqtSignal(dict)
    error_signal = pyqtSignal(str)
    
    def __init__(self, screen_capture: ScreenCapture):
        super().__init__()
        self.screen_capture = screen_capture
        self.running = False
    
    def run(self):
        self.running = True
        while self.running:
            try:
                frame = self.screen_capture.capture_frame()
                if frame is not None:
                    results = self.screen_capture.analyze_frame(frame)
                    self.update_signal.emit({
                        "frame": frame.copy(),
                        "results": results
                    })
                # Limit to maximum 120 FPS
                time.sleep(0.008)
            except Exception as e:
                self.error_signal.emit(f"Error during detection: {str(e)}")
                time.sleep(1)  # Sleep longer on error
    
    def stop(self):
        self.running = False
        self.wait()


class RegionSelector(QMainWindow):
    """Window for selecting a screen region to capture"""
    region_selected = pyqtSignal(dict)
    
    def __init__(self):
        super().__init__()
        self.begin = QPoint()
        self.end = QPoint()
        self.setWindowTitle('Select Region to Analyze')
        self.setWindowFlags(Qt.WindowStaysOnTopHint | Qt.FramelessWindowHint)
        self.setGeometry(0, 0, 3000, 2000)  # Large enough to cover most screens
        self.setWindowOpacity(0.3)
        self.setMouseTracking(True)
        self.selected = False
        
    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setPen(QPen(QColor(255, 0, 0), 3))
        rect = QRect(self.begin, self.end)
        painter.drawRect(rect)
        
    def mousePressEvent(self, event):
        if event.button() == Qt.LeftButton:
            self.begin = event.pos()
            self.end = event.pos()
            self.selected = False
            self.update()
        
    def mouseMoveEvent(self, event):
        if event.buttons() & Qt.LeftButton:
            self.end = event.pos()
            self.update()
        
    def mouseReleaseEvent(self, event):
        if event.button() == Qt.LeftButton:
            self.selected = True
            self.end = event.pos()
            self.update()
            self.select_region()
            
    def select_region(self):
        x1, y1 = min(self.begin.x(), self.end.x()), min(self.begin.y(), self.end.y())
        x2, y2 = max(self.begin.x(), self.end.x()), max(self.begin.y(), self.end.y())
        
        width = x2 - x1
        height = y2 - y1
        
        if width > 10 and height > 10:  # Minimum size check
            self.region_selected.emit({
                "left": x1,
                "top": y1,
                "width": width,
                "height": height
            })
            self.close()
        

class ColorRangeDialog(QMainWindow):
    """Dialog for selecting a color range to detect"""
    range_selected = pyqtSignal(dict)
    
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Define Color Range")
        self.setFixedSize(500, 400)
        
        self.central_widget = QWidget()
        self.setCentralWidget(self.central_widget)
        layout = QVBoxLayout(self.central_widget)
        
        # Name input
        name_layout = QHBoxLayout()
        name_layout.addWidget(QLabel("Color Name:"))
        self.name_input = QLineEdit("New Color")
        name_layout.addWidget(self.name_input)
        layout.addLayout(name_layout)
        
        # Color pickers
        color_layout = QGridLayout()
        
        # Lower HSV
        color_layout.addWidget(QLabel("Lower HSV:"), 0, 0)
        
        # Lower H
        color_layout.addWidget(QLabel("H:"), 1, 0)
        self.lower_h = QSlider(Qt.Horizontal)
        self.lower_h.setRange(0, 179)
        self.lower_h.setValue(0)
        self.lower_h.valueChanged.connect(self.update_preview)
        color_layout.addWidget(self.lower_h, 1, 1)
        
        self.lower_h_spin = QSpinBox()
        self.lower_h_spin.setRange(0, 179)
        self.lower_h_spin.setValue(0)
        self.lower_h_spin.valueChanged.connect(lambda v: self._update_slider_from_spin(self.lower_h, v))
        color_layout.addWidget(self.lower_h_spin, 1, 2)
        
        # Lower S
        color_layout.addWidget(QLabel("S:"), 2, 0)
        self.lower_s = QSlider(Qt.Horizontal)
        self.lower_s.setRange(0, 255)
        self.lower_s.setValue(100)
        self.lower_s.valueChanged.connect(self.update_preview)
        color_layout.addWidget(self.lower_s, 2, 1)
        
        self.lower_s_spin = QSpinBox()
        self.lower_s_spin.setRange(0, 255)
        self.lower_s_spin.setValue(100)
        self.lower_s_spin.valueChanged.connect(lambda v: self._update_slider_from_spin(self.lower_s, v))
        color_layout.addWidget(self.lower_s_spin, 2, 2)
        
        # Lower V
        color_layout.addWidget(QLabel("V:"), 3, 0)
        self.lower_v = QSlider(Qt.Horizontal)
        self.lower_v.setRange(0, 255)
        self.lower_v.setValue(100)
        self.lower_v.valueChanged.connect(self.update_preview)
        color_layout.addWidget(self.lower_v, 3, 1)
        
        self.lower_v_spin = QSpinBox()
        self.lower_v_spin.setRange(0, 255)
        self.lower_v_spin.setValue(100)
        self.lower_v_spin.valueChanged.connect(lambda v: self._update_slider_from_spin(self.lower_v, v))
        color_layout.addWidget(self.lower_v_spin, 3, 2)
        
        # Upper HSV
        color_layout.addWidget(QLabel("Upper HSV:"), 0, 3)
        
        # Upper H
        color_layout.addWidget(QLabel("H:"), 1, 3)
        self.upper_h = QSlider(Qt.Horizontal)
        self.upper_h.setRange(0, 179)
        self.upper_h.setValue(20)
        self.upper_h.valueChanged.connect(self.update_preview)
        color_layout.addWidget(self.upper_h, 1, 4)
        
        self.upper_h_spin = QSpinBox()
        self.upper_h_spin.setRange(0, 179)
        self.upper_h_spin.setValue(20)
        self.upper_h_spin.valueChanged.connect(lambda v: self._update_slider_from_spin(self.upper_h, v))
        color_layout.addWidget(self.upper_h_spin, 1, 5)
        
        # Upper S
        color_layout.addWidget(QLabel("S:"), 2, 3)
        self.upper_s = QSlider(Qt.Horizontal)
        self.upper_s.setRange(0, 255)
        self.upper_s.setValue(255)
        self.upper_s.valueChanged.connect(self.update_preview)
        color_layout.addWidget(self.upper_s, 2, 4)
        
        self.upper_s_spin = QSpinBox()
        self.upper_s_spin.setRange(0, 255)
        self.upper_s_spin.setValue(255)
        self.upper_s_spin.valueChanged.connect(lambda v: self._update_slider_from_spin(self.upper_s, v))
        color_layout.addWidget(self.upper_s_spin, 2, 5)
        
        # Upper V
        color_layout.addWidget(QLabel("V:"), 3, 3)
        self.upper_v = QSlider(Qt.Horizontal)
        self.upper_v.setRange(0, 255)
        self.upper_v.setValue(255)
        self.upper_v.valueChanged.connect(self.update_preview)
        color_layout.addWidget(self.upper_v, 3, 4)
        
        self.upper_v_spin = QSpinBox()
        self.upper_v_spin.setRange(0, 255)
        self.upper_v_spin.setValue(255)
        self.upper_v_spin.valueChanged.connect(lambda v: self._update_slider_from_spin(self.upper_v, v))
        color_layout.addWidget(self.upper_v_spin, 3, 5)
        
        layout.addLayout(color_layout)
        
        # Preview
        preview_box = QGroupBox("Color Preview")
        preview_layout = QVBoxLayout(preview_box)
        self.preview_label = QLabel()
        self.preview_label.setFixedSize(200, 100)
        preview_layout.addWidget(self.preview_label, alignment=Qt.AlignCenter)
        layout.addWidget(preview_box)
        
        # Buttons
        button_layout = QHBoxLayout()
        self.ok_button = QPushButton("Add Color Range")
        self.ok_button.clicked.connect(self.accept)
        self.cancel_button = QPushButton("Cancel")
        self.cancel_button.clicked.connect(self.close)
        
        button_layout.addWidget(self.cancel_button)
        button_layout.addWidget(self.ok_button)
        layout.addLayout(button_layout)
        
        self.update_preview()
    
    def _update_slider_from_spin(self, slider, value):
        """Update slider value from spinbox and trigger preview update"""
        slider.setValue(value)
        self.update_preview()
    
    def update_preview(self):
        """Update the color preview based on slider values"""
        # Update spinboxes from sliders
        self.lower_h_spin.setValue(self.lower_h.value())
        self.lower_s_spin.setValue(self.lower_s.value())
        self.lower_v_spin.setValue(self.lower_v.value())
        self.upper_h_spin.setValue(self.upper_h.value())
        self.upper_s_spin.setValue(self.upper_s.value())
        self.upper_v_spin.setValue(self.upper_v.value())
        
        # Create a preview image
        preview = np.zeros((100, 200, 3), dtype=np.uint8)
        
        # Create a mask using the current HSV values
        hsv_preview = cv2.cvtColor(preview, cv2.COLOR_BGR2HSV)
        
        lower_hsv = (self.lower_h.value(), self.lower_s.value(), self.lower_v.value())
        upper_hsv = (self.upper_h.value(), self.upper_s.value(), self.upper_v.value())
        
        # Fill the preview with a range of colors
        for h in range(180):
            for s in range(0, 256, 4):
                for v in range(0, 256, 4):
                    x = int((h / 180) * 200)
                    y = int((1 - (v / 255)) * 100)
                    
                    if (self.lower_h.value() <= h <= self.upper_h.value() and
                        self.lower_s.value() <= s <= self.upper_s.value() and
                        self.lower_v.value() <= v <= self.upper_v.value()):
                        hsv_preview[y, x] = [h, s, v]
        
        # Convert back to BGR
        preview = cv2.cvtColor(hsv_preview, cv2.COLOR_HSV2BGR)
        
        # Convert to QImage and display
        h, w, c = preview.shape
        q_img = QImage(preview.data, w, h, w * c, QImage.Format_RGB888).rgbSwapped()
        self.preview_label.setPixmap(QPixmap.fromImage(q_img))
    
    def accept(self):
        """Send the selected color range"""
        self.range_selected.emit({
            "name": self.name_input.text(),
            "lower_hsv": (self.lower_h.value(), self.lower_s.value(), self.lower_v.value()),
            "upper_hsv": (self.upper_h.value(), self.upper_s.value(), self.upper_v.value())
        })
        self.close()


class MainWindow(QMainWindow):
    """Main application window"""
    
    def __init__(self):
        super().__init__()
        
        # Initialize screen capture
        self.screen_capture = ScreenCapture()
        
        # Create detection thread
        self.detection_thread = DetectionThread(self.screen_capture)
        self.detection_thread.update_signal.connect(self.update_display)
        self.detection_thread.error_signal.connect(self.handle_error)
        
        # Initialize UI
        self.init_ui()
        
        # Setup hotkeys
        self.setup_hotkeys()
        
        # Settings
        self.settings = QSettings("PixelIdentifier", "PixelIdentifier")
        self.load_settings()
    
    def init_ui(self):
        """Initialize the user interface"""
        self.setWindowTitle("Pixel Color Identifier")
        self.resize(800, 600)
        
        # Central widget and main layout
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        main_layout = QVBoxLayout(central_widget)
        
        # Create tabs
        tabs = QTabWidget()
        main_layout.addWidget(tabs)
        
        # Setup tab
        setup_tab = QWidget()
        setup_layout = QVBoxLayout(setup_tab)
        
        # Region selection
        region_group = QGroupBox("Capture Region")
        region_layout = QVBoxLayout(region_group)
        
        region_info_layout = QGridLayout()
        self.region_label = QLabel("No region selected")
        region_info_layout.addWidget(self.region_label, 0, 0, 1, 2)
        
        select_region_button = QPushButton("Select Region")
        select_region_button.clicked.connect(self.select_region)
        region_info_layout.addWidget(select_region_button, 1, 0)
        
        region_layout.addLayout(region_info_layout)
        setup_layout.addWidget(region_group)
        
        # Color range configuration
        color_group = QGroupBox("Color Detection")
        color_layout = QVBoxLayout(color_group)
        
        color_list_layout = QVBoxLayout()
        color_list_layout.addWidget(QLabel("Defined Color Ranges:"))
        
        self.color_list = QComboBox()
        self.color_list.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        color_list_layout.addWidget(self.color_list)
        
        color_buttons_layout = QHBoxLayout()
        add_color_button = QPushButton("Add New Color Range")
        add_color_button.clicked.connect(self.add_color_range)
        color_buttons_layout.addWidget(add_color_button)
        
        remove_color_button = QPushButton("Remove Selected")
        remove_color_button.clicked.connect(self.remove_color_range)
        color_buttons_layout.addWidget(remove_color_button)
        
        color_list_layout.addLayout(color_buttons_layout)
        color_layout.addLayout(color_list_layout)
        
        # Detection zone configuration
        zone_layout = QVBoxLayout()
        zone_layout.addWidget(QLabel("Detection Zones:"))
        
        self.zone_list = QComboBox()
        self.zone_list.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        zone_layout.addWidget(self.zone_list)
        
        zone_buttons_layout = QHBoxLayout()
        add_zone_button = QPushButton("Add Detection Zone")
        add_zone_button.clicked.connect(self.add_detection_zone)
        zone_buttons_layout.addWidget(add_zone_button)
        
        remove_zone_button = QPushButton("Remove Zone")
        remove_zone_button.clicked.connect(self.remove_detection_zone)
        zone_buttons_layout.addWidget(remove_zone_button)
        
        zone_layout.addLayout(zone_buttons_layout)
        color_layout.addLayout(zone_layout)
        
        setup_layout.addWidget(color_group)
        
        # Settings group
        settings_group = QGroupBox("Settings")
        settings_layout = QVBoxLayout(settings_group)
        
        # Hotkey settings
        hotkey_layout = QHBoxLayout()
        hotkey_layout.addWidget(QLabel("Toggle Detection Hotkey:"))
        self.hotkey_input = QLineEdit("F2")
        hotkey_layout.addWidget(self.hotkey_input)
        settings_layout.addLayout(hotkey_layout)
        
        # Sensitivity settings
        sensitivity_layout = QHBoxLayout()
        sensitivity_layout.addWidget(QLabel("Detection Threshold (%):"))
        self.threshold_spinner = QSpinBox()
        self.threshold_spinner.setRange(1, 100)
        self.threshold_spinner.setValue(10)
        sensitivity_layout.addWidget(self.threshold_spinner)
        settings_layout.addLayout(sensitivity_layout)
        
        # Save/Load Settings
        save_load_layout = QHBoxLayout()
        save_settings_button = QPushButton("Save Settings")
        save_settings_button.clicked.connect(self.save_settings)
        save_load_layout.addWidget(save_settings_button)
        
        load_settings_button = QPushButton("Load Settings")
        load_settings_button.clicked.connect(self.load_settings_file)
        save_load_layout.addWidget(load_settings_button)
        settings_layout.addLayout(save_load_layout)
        
        setup_layout.addWidget(settings_group)
        
        tabs.addTab(setup_tab, "Setup")
        
        # Monitor tab
        monitor_tab = QWidget()
        monitor_layout = QVBoxLayout(monitor_tab)
        
        # Status and controls
        status_layout = QHBoxLayout()
        self.status_label = QLabel("Detection Status: Inactive")
        status_layout.addWidget(self.status_label)
        
        self.toggle_button = QPushButton("Start Detection")
        self.toggle_button.clicked.connect(self.toggle_detection)
        status_layout.addWidget(self.toggle_button)
        
        monitor_layout.addLayout(status_layout)
        
        # Preview
        preview_group = QGroupBox("Live Preview")
        preview_layout = QVBoxLayout(preview_group)
        self.preview_label = QLabel("No preview available")
        self.preview_label.setAlignment(Qt.AlignCenter)
        self.preview_label.setMinimumSize(320, 240)
        preview_layout.addWidget(self.preview_label)
        monitor_layout.addWidget(preview_group)
        
        # Results display
        results_group = QGroupBox("Detection Results")
        results_layout = QVBoxLayout(results_group)
        self.results_label = QLabel("No results yet")
        results_layout.addWidget(self.results_label)
        monitor_layout.addWidget(results_group)
        
        # Performance display
        performance_layout = QHBoxLayout()
        self.fps_label = QLabel("FPS: 0")
        performance_layout.addWidget(self.fps_label)
        
        self.latency_label = QLabel("Latency: 0 ms")
        performance_layout.addWidget(self.latency_label)
        
        monitor_layout.addLayout(performance_layout)
        
        tabs.addTab(monitor_tab, "Monitor")
        
        # Help tab
        help_tab = QWidget()
        help_layout = QVBoxLayout(help_tab)
        
        help_text = """
        <h2>Pixel Color Identifier Help</h2>
        
        <h3>Overview</h3>
        <p>This tool allows you to detect specific colors on your screen in real-time. Use it to:</p>
        <ul>
            <li>Analyze color patterns in applications</li>
            <li>Learn about computer vision techniques</li>
            <li>Study real-time image processing</li>
        </ul>
        
        <h3>Getting Started</h3>
        <ol>
            <li>Go to <b>Setup</b> tab and select a screen region to analyze</li>
            <li>Add at least one color range to detect</li>
            <li>Optionally, add detection zones within your region</li>
            <li>Switch to <b>Monitor</b> tab and click <b>Start Detection</b></li>
            <li>You can use the hotkey (default: F2) to toggle detection</li>
        </ol>
        
        <h3>Educational Purpose</h3>
        <p>This tool is designed for educational purposes only. Please use responsibly and do not use to interfere with software or violate terms of service.</p>
        """
        
        help_label = QLabel(help_text)
        help_label.setWordWrap(True)
        help_layout.addWidget(help_label)
        
        tabs.addTab(help_tab, "Help")
        
        # Status bar
        self.statusBar().showMessage("Ready")
    
    def select_region(self):
        """Open the region selector window"""
        self.region_selector = RegionSelector()
        self.region_selector.region_selected.connect(self.set_region)
        self.region_selector.show()
    
    def set_region(self, region):
        """Set the screen region for capture"""
        self.screen_capture.set_monitor(
            region["left"], region["top"], 
            region["width"], region["height"]
        )
        self.region_label.setText(
            f"Region: Left={region['left']}, Top={region['top']}, "
            f"Width={region['width']}, Height={region['height']}"
        )
        self.statusBar().showMessage("Region set successfully", 3000)
    
    def add_color_range(self):
        """Open the color range selector dialog"""
        self.color_dialog = ColorRangeDialog(self)
        self.color_dialog.range_selected.connect(self.set_color_range)
        self.color_dialog.show()
    
    def set_color_range(self, color_range):
        """Add a color range to the screen capture"""
        index = self.screen_capture.add_color_range(
            color_range["name"],
            color_range["lower_hsv"],
            color_range["upper_hsv"]
        )
        self.color_list.addItem(color_range["name"])
        self.statusBar().showMessage(f"Added color range: {color_range['name']}", 3000)
    
    def remove_color_range(self):
        """Remove the selected color range"""
        index = self.color_list.currentIndex()
        if index >= 0 and index < len(self.screen_capture.color_ranges):
            name = self.screen_capture.color_ranges[index]["name"]
            self.screen_capture.color_ranges.pop(index)
            self.color_list.removeItem(index)
            self.statusBar().showMessage(f"Removed color range: {name}", 3000)
    
    def add_detection_zone(self):
        """Add a detection zone from dialog"""
        # For simplicity, we'll add a zone in the center of the capture region
        if not self.screen_capture.monitor:
            QMessageBox.warning(self, "Warning", "Please select a capture region first")
            return
            
        width = self.screen_capture.monitor["width"]
        height = self.screen_capture.monitor["height"]
        
        # Default zone size - 25% of the capture area
        zone_width = width // 4
        zone_height = height // 4
        
        # Center position
        x = (width - zone_width) // 2
        y = (height - zone_height) // 2
        
        zone_name = f"Zone {len(self.screen_capture.detection_zones) + 1}"
        
        index = self.screen_capture.add_detection_zone(
            x, y, zone_width, zone_height, zone_name
        )
        self.zone_list.addItem(zone_name)
        self.statusBar().showMessage(f"Added detection zone: {zone_name}", 3000)
    
    def remove_detection_zone(self):
        """Remove the selected detection zone"""
        index = self.zone_list.currentIndex()
        if index >= 0 and index < len(self.screen_capture.detection_zones):
            name = self.screen_capture.detection_zones[index]["name"]
            self.screen_capture.detection_zones.pop(index)
            self.zone_list.removeItem(index)
            self.statusBar().showMessage(f"Removed detection zone: {name}", 3000)
    
    def toggle_detection(self):
        """Toggle the detection process"""
        if self.detection_thread.running:
            self.detection_thread.stop()
            self.toggle_button.setText("Start Detection")
            self.status_label.setText("Detection Status: Inactive")
            self.screen_capture.toggle_detection(False)
        else:
            if not self.screen_capture.monitor:
                QMessageBox.warning(self, "Warning", "Please select a capture region first")
                return
                
            if not self.screen_capture.color_ranges:
                QMessageBox.warning(self, "Warning", "Please add at least one color range")
                return
                
            self.screen_capture.toggle_detection(True)
            self.detection_thread.start()
            self.toggle_button.setText("Stop Detection")
            self.status_label.setText("Detection Status: Active")
    
    def update_display(self, data):
        """Update the display with detection results"""
        frame = data["frame"]
        results = data["results"]
        
        # Update FPS display
        self.fps_label.setText(f"FPS: {results['fps']:.1f}")
        
        # Convert frame to QImage for display
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        h, w, c = rgb_frame.shape
        
        # Resize if needed to fit the display
        max_w, max_h = 320, 240
        if w > max_w or h > max_h:
            scale = min(max_w / w, max_h / h)
            w, h = int(w * scale), int(h * scale)
            rgb_frame = cv2.resize(rgb_frame, (w, h))
        
        # Draw detection zones on the preview
        for zone in self.screen_capture.detection_zones:
            # Scale coordinates if we resized the image
            x = int(zone["x"] * (w / frame.shape[1]))
            y = int(zone["y"] * (h / frame.shape[0]))
            width = int(zone["width"] * (w / frame.shape[1]))
            height = int(zone["height"] * (h / frame.shape[0]))
            
            # Draw rectangle
            cv2.rectangle(rgb_frame, (x, y), (x + width, y + height), (0, 255, 0), 2)
            
            # Draw name
            cv2.putText(rgb_frame, zone["name"], (x, y - 5),
                      cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
        
        # Mark detection centers on the preview
        for zone_result in results["zones"]:
            for detection in zone_result["detections"]:
                if detection["center_x"] is not None and detection["center_y"] is not None:
                    # Scale coordinates if we resized the image
                    cx = int(detection["center_x"] * (w / frame.shape[1]))
                    cy = int(detection["center_y"] * (h / frame.shape[0]))
                    
                    # Draw a circle at the center
                    cv2.circle(rgb_frame, (cx, cy), 5, (0, 0, 255), -1)
                    
                    # Draw the color name
                    cv2.putText(rgb_frame, detection["color_name"], (cx + 5, cy + 5),
                              cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
        
        # Convert to QImage and display
        bytes_per_line = c * w
        q_img = QImage(rgb_frame.data, w, h, bytes_per_line, QImage.Format_RGB888)
        self.preview_label.setPixmap(QPixmap.fromImage(q_img))
        
        # Update results text
        results_text = f"Detection Results:\n"
        for zone_result in results["zones"]:
            results_text += f"\n{zone_result['name']}:\n"
            
            for detection in zone_result["detections"]:
                percentage = detection["percentage"]
                threshold = self.threshold_spinner.value()
                
                results_text += f"  {detection['color_name']}: "
                if percentage >= threshold:
                    results_text += f"{percentage:.1f}% (DETECTED)\n"
                else:
                    results_text += f"{percentage:.1f}%\n"
                
        self.results_label.setText(results_text)
    
    def setup_hotkeys(self):
        """Setup global hotkeys"""
        try:
            keyboard.add_hotkey('F2', self.toggle_detection_hotkey)
            keyboard.add_hotkey('esc', self.exit_application)
        except Exception as e:
            QMessageBox.warning(self, "Warning", f"Failed to register hotkeys: {str(e)}")
    
    def toggle_detection_hotkey(self):
        """Toggle detection via hotkey"""
        self.toggle_detection()
    
    def exit_application(self):
        """Clean exit of the application"""
        if self.detection_thread.running:
            self.detection_thread.stop()
        QApplication.quit()
    
    def save_settings(self):
        """Save current settings"""
        if not self.screen_capture.monitor:
            QMessageBox.warning(self, "Warning", "Please select a capture region first")
            return
            
        settings = {
            "monitor": self.screen_capture.monitor,
            "color_ranges": [],
            "detection_zones": self.screen_capture.detection_zones,
            "hotkey": self.hotkey_input.text(),
            "threshold": self.threshold_spinner.value()
        }
        
        # Convert numpy arrays to lists for JSON serialization
        for color_range in self.screen_capture.color_ranges:
            settings["color_ranges"].append({
                "name": color_range["name"],
                "lower_hsv": color_range["lower_hsv"].tolist(),
                "upper_hsv": color_range["upper_hsv"].tolist()
            })
        
        # Save to QSettings
        self.settings.setValue("settings", json.dumps(settings))
        
        # Also offer to save to file
        file_path, _ = QFileDialog.getSaveFileName(
            self, "Save Settings", "", "JSON Files (*.json)"
        )
        
        if file_path:
            with open(file_path, 'w') as f:
                json.dump(settings, f)
            self.statusBar().showMessage(f"Settings saved to {file_path}", 3000)
    
    def load_settings(self):
        """Load settings from QSettings"""
        settings_json = self.settings.value("settings")
        if settings_json:
            try:
                self._apply_settings(json.loads(settings_json))
                self.statusBar().showMessage("Settings loaded", 3000)
            except Exception as e:
                QMessageBox.warning(self, "Warning", f"Failed to load settings: {str(e)}")
    
    def load_settings_file(self):
        """Load settings from a file"""
        file_path, _ = QFileDialog.getOpenFileName(
            self, "Load Settings", "", "JSON Files (*.json)"
        )
        
        if file_path:
            try:
                with open(file_path, 'r') as f:
                    settings = json.load(f)
                self._apply_settings(settings)
                self.statusBar().showMessage(f"Settings loaded from {file_path}", 3000)
            except Exception as e:
                QMessageBox.warning(self, "Warning", f"Failed to load settings: {str(e)}")
    
    def _apply_settings(self, settings):
        """Apply the loaded settings"""
        # Set monitor
        if "monitor" in settings:
            self.screen_capture.set_monitor(
                settings["monitor"]["left"],
                settings["monitor"]["top"],
                settings["monitor"]["width"],
                settings["monitor"]["height"]
            )
            self.region_label.setText(
                f"Region: Left={settings['monitor']['left']}, Top={settings['monitor']['top']}, "
                f"Width={settings['monitor']['width']}, Height={settings['monitor']['height']}"
            )
        
        # Set color ranges
        if "color_ranges" in settings:
            self.screen_capture.color_ranges = []
            self.color_list.clear()
            
            for color_range in settings["color_ranges"]:
                self.screen_capture.add_color_range(
                    color_range["name"],
                    tuple(color_range["lower_hsv"]),
                    tuple(color_range["upper_hsv"])
                )
                self.color_list.addItem(color_range["name"])
        
        # Set detection zones
        if "detection_zones" in settings:
            self.screen_capture.detection_zones = settings["detection_zones"]
            self.zone_list.clear()
            
            for zone in settings["detection_zones"]:
                self.zone_list.addItem(zone["name"])
        
        # Set other settings
        if "hotkey" in settings:
            self.hotkey_input.setText(settings["hotkey"])
            
        if "threshold" in settings:
            self.threshold_spinner.setValue(settings["threshold"])
    
    def closeEvent(self, event):
        """Handle window close event"""
        if self.detection_thread.running:
            self.detection_thread.stop()
        event.accept()
    
    def handle_error(self, error_message):
        """Handle errors from the detection thread"""
        self.statusBar().showMessage(error_message, 5000)
        
        # If the thread has an error, stop it
        if self.detection_thread.running:
            self.detection_thread.stop()
            self.toggle_button.setText("Start Detection")
            self.status_label.setText("Detection Status: Error")
            self.screen_capture.toggle_detection(False) 