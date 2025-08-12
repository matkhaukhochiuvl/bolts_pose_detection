import pyrealsense2 as rs
import numpy as np
import open3d as o3d

# Initialize the RealSense pipeline
pipeline = rs.pipeline()
config = rs.config()
config.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 30)
config.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)

# Start streaming
pipeline.start(config)

# Define screen rectangle coordinates (example values)
x1, y1 = 0, 0  # Top-left corner
x2, y2 = 500, 350  # Bottom-right corner

try:
    # Wait for frames
    frames = pipeline.wait_for_frames()
    
    # Align depth to color
    align = rs.align(rs.stream.color)
    aligned_frames = align.process(frames)
    depth_frame = aligned_frames.get_depth_frame()
    color_frame = aligned_frames.get_color_frame()

    if not depth_frame or not color_frame:
        raise RuntimeError("Failed to capture frames")

    # Convert frames to numpy arrays
    depth_image = np.asanyarray(depth_frame.get_data())
    color_image = np.asanyarray(color_frame.get_data())

    # Crop the ROI from depth and color images
    depth_roi = depth_image[y1:y2, x1:x2]
    color_roi = color_image[y1:y2, x1:x2]

    # Intrinsics of the depth sensor
    intrinsics = depth_frame.profile.as_video_stream_profile().intrinsics

    # Create a point cloud from the ROI
    points = []
    colors = []
    for v in range(depth_roi.shape[0]):
        for u in range(depth_roi.shape[1]):
            depth_value = depth_roi[v, u]
            if depth_value > 0:  # Ignore invalid depth values
                depth_point = rs.rs2_deproject_pixel_to_point(
                    intrinsics, [u + x1, v + y1], depth_value
                )
                points.append(depth_point)
                colors.append(color_roi[v, u] / 255.0)  # Normalize color

    # Create Open3D point cloud
    point_cloud = o3d.geometry.PointCloud()
    point_cloud.points = o3d.utility.Vector3dVector(np.array(points))
    point_cloud.colors = o3d.utility.Vector3dVector(np.array(colors))

    # Save to a PLY file
    o3d.io.write_point_cloud("ply_file/cropped_pointcloud.ply", point_cloud)
    print("Point cloud saved to 'cropped_pointcloud.ply'")

finally:
    pipeline.stop()
