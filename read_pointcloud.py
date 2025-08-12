import open3d as o3d

# Load the .ply file
def read_pc():
    ply_file_path = "ply_file/full_pointcloud_0.ply"
    point_cloud = o3d.io.read_point_cloud(ply_file_path)

    # Print information about the point cloud
    print("Loaded point cloud:")
    print(point_cloud)
    print(f"Number of points: {len(point_cloud.points)}")
    downpcd = point_cloud.voxel_down_sample(voxel_size=0.0025)
    print(f"Number of points: {len(downpcd.points)}")
    # Visualize the point cloud
    downpcd.estimate_normals(
        search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=0.1, max_nn=30))


    o3d.visualization.draw_geometries([downpcd],
                                    point_show_normal=False)
read_pc()