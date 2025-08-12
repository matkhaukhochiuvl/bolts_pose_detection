import open3d as o3d
import numpy as np

# Load the point cloud from file
pcd = o3d.io.read_point_cloud("ply_file/full_pointcloud_8.ply")

# Check if point cloud was loaded successfully
if pcd.is_empty():
    print("Error: Point cloud is empty!")
    exit()

# Print basic information about the point cloud
print(f"Number of points: {len(pcd.points)}")
print(f"Point cloud bounds: {pcd.get_min_bound()} to {pcd.get_max_bound()}")

# Convert to NumPy array
points = np.asarray(pcd.points)

# Check if points array is valid
if len(points) == 0:
    print("Error: No points in the array!")
    exit()

# Calculate statistics for Z coordinate
z_mean = np.mean(points[:, 2])
z_min = np.min(points[:, 2])
z_max = np.max(points[:, 2])
z_range = z_max - z_min

print("\nZ-coordinate statistics:")
print(f"Mean Z: {z_mean}")
print(f"Min Z: {z_min}")
print(f"Max Z: {z_max}")
print(f"Z Range: {z_range}")

# Set threshold for background removal
# Points with Z value above this threshold will be considered background
z_threshold = z_mean - 0.05 * z_range  # Adjust this multiplier (0.3) as needed
print(f"\nThreshold value: {z_threshold}")

# Create mask for points below threshold
mask = points[:, 2] < z_threshold
filtered_points = points[mask]

print(f"\nOriginal number of points: {len(points)}")
print(f"Number of points after filtering: {len(filtered_points)}")
print(f"Points removed: {len(points) - len(filtered_points)}")

# Convert back to Open3D point cloud
pcd_from_array = o3d.geometry.PointCloud()
pcd_from_array.points = o3d.utility.Vector3dVector(filtered_points)

# Add some basic visualization settings
vis = o3d.visualization.Visualizer()
vis.create_window()
vis.add_geometry(pcd_from_array)

# Set background to black

# Set up camera view
ctr = vis.get_view_control()
ctr.set_zoom(0.8)
ctr.set_front([0, 0, -1])
ctr.set_lookat(pcd_from_array.get_center())
ctr.set_up([0, -1, 0])

# Run visualization
vis.run()
vis.destroy_window()

# Save the filtered point cloud
o3d.io.write_point_cloud("filtered_shoe.ply", pcd_from_array)
