import open3d as o3d
import numpy as np

# Load the .ply file
ply_file = "ply_file/full_pointcloud_6.ply"  # Replace with your .ply file path
point_cloud = o3d.io.read_point_cloud(ply_file)

# Convert to numpy array (Nx3 matrix: X, Y, Z)
points = np.asarray(point_cloud.points)

# Define the resolution of the 2D grid
resolution = 256  # Adjust based on your requirements

# Normalize X and Y to fit into a grid
x_min, x_max = points[:, 0].min(), points[:, 0].max()
y_min, y_max = points[:, 1].min(), points[:, 1].max()
x_normalized = ((points[:, 0] - x_min) / (x_max - x_min) * (resolution - 1)).astype(int)
y_normalized = ((points[:, 1] - y_min) / (y_max - y_min) * (resolution - 1)).astype(int)

# Initialize a depth array (2D grid)
depth_array = np.full((resolution, resolution), np.nan)  # Use NaN for empty spaces

# Fill the depth array with Z values (depth)
for x, y, z in zip(x_normalized, y_normalized, points[:, 2]):
    depth_array[y, x] = z  # Note: Y comes first in array indexing (row, column)

# Optionally, interpolate missing values (NaNs)
from scipy.ndimage import gaussian_filter
depth_array_filled = np.nan_to_num(gaussian_filter(depth_array, sigma=1))

# Save or visualize the depth array
print("Depth array shape:", depth_array.shape)
print("Sample depth array:\n", depth_array_filled)
