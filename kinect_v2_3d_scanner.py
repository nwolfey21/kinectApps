import sys
import numpy as np
import cv2
import os
from datetime import datetime

from pykinect2 import PyKinectV2
from pykinect2 import PyKinectRuntime


class Kinect3DScanner:
    """
    3D Scanner using Kinect v2 depth sensor.
    Captures depth data and converts it to 3D point clouds,
    then exports to OBJ format for use in Blender.
    """
    
    def __init__(self, downsample_factor=1):
        """
        Initialize the 3D scanner.
        
        Args:
            downsample_factor: Downsample depth image by this factor (1 = no downsampling, 2 = half resolution)
        """
        self.kinect = None
        self.point_cloud = []  # List of (x, y, z) tuples
        self.colors = []  # List of (r, g, b) tuples for each point
        self.scanning = False
        self.frame_count = 0
        self.downsample_factor = downsample_factor
        
        # Kinect v2 camera intrinsics (approximate values)
        # These are used to convert depth pixels to 3D coordinates
        self.depth_width = 512
        self.depth_height = 424
        self.fx = 365.456  # Focal length x
        self.fy = 365.456  # Focal length y
        self.cx = 254.878  # Principal point x
        self.cy = 205.395  # Principal point y
        
        # Adjust intrinsics if downsampling
        if downsample_factor > 1:
            self.depth_width //= downsample_factor
            self.depth_height //= downsample_factor
            self.fx /= downsample_factor
            self.fy /= downsample_factor
            self.cx /= downsample_factor
            self.cy /= downsample_factor
        
    def initialize(self):
        """Initialize the Kinect sensor."""
        print("Initializing Kinect v2 for 3D Scanning...")
        try:
            self.kinect = PyKinectRuntime.PyKinectRuntime(
                PyKinectV2.FrameSourceTypes_Color |
                PyKinectV2.FrameSourceTypes_Depth
            )
        except Exception as e:
            print("ERROR: Unable to initialize Kinect v2:")
            print(e)
            return False
        
        print("Kinect initialized successfully!")
        return True
    
    def depth_to_point_cloud(self, depth_frame, color_frame=None):
        """
        Convert depth frame to 3D point cloud.
        
        Args:
            depth_frame: Depth frame array (512x424)
            color_frame: Optional color frame for coloring points
        
        Returns:
            points: List of (x, y, z) tuples
            colors: List of (r, g, b) tuples
        """
        # Reshape depth frame if needed
        original_height = 424
        original_width = 512
        
        if depth_frame.shape != (original_height, original_width):
            depth_frame = depth_frame.reshape((original_height, original_width))
        
        # Downsample if needed
        if self.downsample_factor > 1:
            depth_frame = depth_frame[::self.downsample_factor, ::self.downsample_factor]
        
        # Get actual dimensions after downsampling
        height, width = depth_frame.shape
        
        # Get color frame if available
        color_img = None
        if color_frame is not None:
            color_img = color_frame.reshape(
                (self.kinect.color_frame_desc.Height,
                 self.kinect.color_frame_desc.Width, 4)
            ).astype(np.uint8)
            color_img = cv2.cvtColor(color_img, cv2.COLOR_BGRA2BGR)
        
        # Convert depth values from mm to meters
        depth_m = depth_frame.astype(np.float32) / 1000.0
        
        # Create coordinate grids
        u, v = np.meshgrid(np.arange(width), np.arange(height))
        
        # Convert to 3D coordinates using camera intrinsics
        # x = (u - cx) * z / fx
        # y = (v - cy) * z / fy
        # z = depth
        
        # Filter out invalid depth values (0 or too far)
        valid_mask = (depth_m > 0.5) & (depth_m < 4.5)  # 0.5m to 4.5m range
        
        # Calculate 3D coordinates
        x = (u - self.cx) * depth_m / self.fx
        y = (v - self.cy) * depth_m / self.fy
        z = depth_m
        
        # Extract valid points
        valid_x = x[valid_mask]
        valid_y = y[valid_mask]
        valid_z = z[valid_mask]
        
        # Stack into points
        frame_points = np.stack([valid_x, valid_y, valid_z], axis=-1)
        
        # Get colors if color frame is available
        if color_img is not None:
            # Map depth coordinates to color coordinates
            # Kinect v2 color resolution is 1920x1080
            # We need to map depth pixels to color pixels
            color_u = u[valid_mask]
            color_v = v[valid_mask]
            
            # Scale depth coordinates to color coordinates
            # This is approximate - for better accuracy, use coordinate mapper
            # Account for downsampling in original depth dimensions
            original_depth_width = 512
            original_depth_height = 424
            color_scale_x = self.kinect.color_frame_desc.Width / original_depth_width
            color_scale_y = self.kinect.color_frame_desc.Height / original_depth_height
            
            # Scale back to original depth coordinates before mapping to color
            color_u_original = color_u * self.downsample_factor
            color_v_original = color_v * self.downsample_factor
            
            color_u_scaled = (color_u_original * color_scale_x).astype(int)
            color_v_scaled = (color_v_original * color_scale_y).astype(int)
            
            # Clamp to valid range
            color_u_scaled = np.clip(color_u_scaled, 0, self.kinect.color_frame_desc.Width - 1)
            color_v_scaled = np.clip(color_v_scaled, 0, self.kinect.color_frame_desc.Height - 1)
            
            # Extract colors (BGR to RGB)
            frame_colors = color_img[color_v_scaled, color_u_scaled]
            frame_colors = frame_colors[:, ::-1]  # BGR to RGB
        else:
            # Use depth-based coloring if no color frame
            depth_colors = depth_m[valid_mask]
            # Normalize depth to 0-255 range
            depth_normalized = ((depth_colors - 0.5) / 4.0 * 255).astype(np.uint8)
            # Create grayscale colors
            frame_colors = np.stack([depth_normalized, depth_normalized, depth_normalized], axis=-1)
        
        return frame_points.tolist(), frame_colors.tolist()
    
    def add_frame_to_cloud(self, depth_frame, color_frame=None):
        """Add a depth frame to the accumulated point cloud."""
        points, colors = self.depth_to_point_cloud(depth_frame, color_frame)
        
        # Filter points that are too close to existing points (optional - reduces duplicates)
        # For now, we'll just add all points
        self.point_cloud.extend(points)
        self.colors.extend(colors)
        self.frame_count += 1
        
        print(f"Frame {self.frame_count}: Added {len(points)} points. Total: {len(self.point_cloud)} points")
    
    def clear_cloud(self):
        """Clear the accumulated point cloud."""
        self.point_cloud = []
        self.colors = []
        self.frame_count = 0
        print("Point cloud cleared.")
    
    def export_to_obj(self, filename):
        """
        Export point cloud to OBJ format (Blender-compatible).
        
        Args:
            filename: Output filename (should end with .obj)
        """
        if not self.point_cloud:
            print("Error: No point cloud data to export!")
            return False
        
        print(f"Exporting {len(self.point_cloud)} points to {filename}...")
        
        try:
            with open(filename, 'w') as f:
                # Write header
                f.write("# 3D Point Cloud from Kinect v2 Scanner\n")
                f.write(f"# Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
                f.write(f"# Total points: {len(self.point_cloud)}\n")
                f.write(f"# Frames captured: {self.frame_count}\n\n")
                
                # Write vertices
                for point in self.point_cloud:
                    f.write(f"v {point[0]:.6f} {point[1]:.6f} {point[2]:.6f}\n")
                
                # Write vertex colors (using OBJ format with mtl file)
                # For simplicity, we'll write colors as comments or use a simple format
                # Blender can import OBJ files, and we can add colors via MTL file
                f.write("\n# Vertex colors (RGB normalized 0-1)\n")
                for i, color in enumerate(self.colors):
                    r = color[0] / 255.0
                    g = color[1] / 255.0
                    b = color[2] / 255.0
                    f.write(f"# vc {i+1} {r:.6f} {g:.6f} {b:.6f}\n")
            
            print(f"Successfully exported to {filename}")
            print(f"File size: {os.path.getsize(filename) / 1024:.2f} KB")
            return True
            
        except Exception as e:
            print(f"Error exporting to OBJ: {e}")
            return False
    
    def export_to_ply(self, filename):
        """
        Export point cloud to PLY format (better color support for Blender).
        
        Args:
            filename: Output filename (should end with .ply)
        """
        if not self.point_cloud:
            print("Error: No point cloud data to export!")
            return False
        
        print(f"Exporting {len(self.point_cloud)} points to {filename}...")
        
        try:
            with open(filename, 'w') as f:
                # Write PLY header
                f.write("ply\n")
                f.write("format ascii 1.0\n")
                f.write(f"comment Generated by Kinect v2 3D Scanner\n")
                f.write(f"comment Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
                f.write(f"comment Frames captured: {self.frame_count}\n")
                f.write(f"element vertex {len(self.point_cloud)}\n")
                f.write("property float x\n")
                f.write("property float y\n")
                f.write("property float z\n")
                f.write("property uchar red\n")
                f.write("property uchar green\n")
                f.write("property uchar blue\n")
                f.write("end_header\n")
                
                # Write vertices with colors
                for point, color in zip(self.point_cloud, self.colors):
                    f.write(f"{point[0]:.6f} {point[1]:.6f} {point[2]:.6f} "
                           f"{int(color[0])} {int(color[1])} {int(color[2])}\n")
            
            print(f"Successfully exported to {filename}")
            print(f"File size: {os.path.getsize(filename) / 1024:.2f} KB")
            return True
            
        except Exception as e:
            print(f"Error exporting to PLY: {e}")
            return False
    
    def run(self):
        """Main scanning loop."""
        if not self.initialize():
            return
        
        print("\n=== Kinect v2 3D Scanner ===")
        print("Controls:")
        print("  SPACE - Start/Stop scanning")
        print("  'c'   - Clear point cloud")
        print("  's'   - Save point cloud (OBJ format)")
        print("  'p'   - Save point cloud (PLY format)")
        print("  ESC   - Quit")
        print("\nPlace object in front of Kinect and press SPACE to start scanning!")
        print("Move the object or rotate it to capture from multiple angles.")
        print("Press SPACE again to stop scanning, then press 's' or 'p' to save.\n")
        
        color_img = None
        depth_img = None
        
        while True:
            # Handle color frame
            if self.kinect.has_new_color_frame():
                color_frame = self.kinect.get_last_color_frame()
                color_img = color_frame.reshape(
                    (self.kinect.color_frame_desc.Height,
                     self.kinect.color_frame_desc.Width, 4)
                ).astype(np.uint8)
                color_img = cv2.cvtColor(color_img, cv2.COLOR_BGRA2BGR)
            
            # Handle depth frame
            if self.kinect.has_new_depth_frame():
                depth_frame = self.kinect.get_last_depth_frame()
                depth_img = depth_frame.reshape(
                    (self.kinect.depth_frame_desc.Height,
                     self.kinect.depth_frame_desc.Width)
                ).astype(np.uint16)
                
                # Add to point cloud if scanning
                if self.scanning:
                    # Get color frame data if available
                    color_frame_data = None
                    if self.kinect.has_new_color_frame() or color_img is not None:
                        try:
                            color_frame_data = self.kinect.get_last_color_frame()
                        except:
                            pass
                    self.add_frame_to_cloud(depth_frame, color_frame_data)
            
            # Display visualization
            if depth_img is not None:
                # Create depth visualization
                depth_vis = cv2.convertScaleAbs(depth_img, alpha=0.03)
                depth_vis = cv2.applyColorMap(depth_vis, cv2.COLORMAP_JET)
                
                # Add status overlay
                status_text = "SCANNING..." if self.scanning else "Ready (Press SPACE to scan)"
                cv2.putText(depth_vis, status_text, (10, 30),
                           cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
                
                point_count_text = f"Points: {len(self.point_cloud)}"
                cv2.putText(depth_vis, point_count_text, (10, 70),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                
                frame_text = f"Frames: {self.frame_count}"
                cv2.putText(depth_vis, frame_text, (10, 110),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                
                cv2.imshow("Kinect Depth - 3D Scanner", depth_vis)
            
            if color_img is not None:
                # Add status overlay to color image too
                status_text = "SCANNING..." if self.scanning else "Ready"
                cv2.putText(color_img, status_text, (10, 30),
                           cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0) if self.scanning else (255, 255, 255), 2)
                cv2.imshow("Kinect Color - 3D Scanner", color_img)
            
            # Handle keyboard input
            key = cv2.waitKey(1) & 0xFF
            
            if key == 27:  # ESC
                break
            elif key == ord(' '):  # SPACE
                self.scanning = not self.scanning
                if self.scanning:
                    print("Scanning started...")
                else:
                    print("Scanning stopped.")
            elif key == ord('c'):  # Clear
                self.clear_cloud()
            elif key == ord('s'):  # Save OBJ
                if self.point_cloud:
                    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                    filename = f"scan_{timestamp}.obj"
                    self.export_to_obj(filename)
                    print(f"\nTo import in Blender:")
                    print(f"  1. File > Import > Wavefront (.obj)")
                    print(f"  2. Select '{filename}'")
                    print(f"  3. Enable 'Vertex Colors' if available\n")
                else:
                    print("No point cloud to save!")
            elif key == ord('p'):  # Save PLY
                if self.point_cloud:
                    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                    filename = f"scan_{timestamp}.ply"
                    self.export_to_ply(filename)
                    print(f"\nTo import in Blender:")
                    print(f"  1. File > Import > Stanford (.ply)")
                    print(f"  2. Select '{filename}'")
                    print(f"  3. Colors should be automatically loaded\n")
                else:
                    print("No point cloud to save!")
        
        cv2.destroyAllWindows()
        print("\nScanner closed.")


def main():
    scanner = Kinect3DScanner()
    scanner.run()


if __name__ == "__main__":
    main()
