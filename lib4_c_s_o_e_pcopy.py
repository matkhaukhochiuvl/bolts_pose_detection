import pyrealsense2 as rs
import numpy as np
import open3d as o3d
import cv2
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.linear_model import RANSACRegressor
from sklearn.preprocessing import PolynomialFeatures
from sklearn.pipeline import make_pipeline

def crop_pointcloud(depth_image,color_image,depth_frame,results,count):
    for result in results:
        for box in result.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            depth_roi = depth_image[y1:y2, x1:x2]
            color_roi = color_image[y1:y2, x1:x2]
            print(depth_roi.shape,'afjianfkjafa')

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
            # o3d.io.write_point_cloud(f"ply_file/cropped_pointcloud_{count}.ply", point_cloud)
            o3d.io.write_point_cloud(f"ply_file/cropped_pointcloud_1lan.ply", point_cloud)
            count+=1
    return count
def capture(results,color_image):
    count_img=0
    for result in results:
        for box in result.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            color_roi = color_image[y1:y2, x1:x2]
            cv2.imwrite(f'image/captured_image_{count_img}.jpg', color_roi)
            count_img+=1
def capture_full(c_full,color_image):
    cv2.imwrite(f'image/captured_imagef_{c_full}.jpg', color_image)
    c_full+=1
    return c_full
def find_x_y_height(binary,depth_image):
    left = binary[:,:len(binary[0])//2]
    right = binary[:,len(binary[0])//2:]
    
    
    data = np.where(binary>100)
    x = data[0]
    y = data[1]

    bicop = np.copy(binary)
    
    # Gom tất cả điểm vào một mảng
    points = np.column_stack((x, y))

    # Tính PCA
    pca = PCA(n_components=2)
    pca.fit(points)

    # Trục chính của PCA
    principal_axis = pca.components_[0]  # Vector hướng của trục chính
    center = pca.mean_  # Tâm của đám mây điểm

    # Đường thẳng đối xứng
    m = principal_axis[1] / principal_axis[0]  # Hệ số góc
    c = center[1] - m * center[0]  # Tung độ gốc
    x,y = np.indices(binary.shape)
    xy_pos = np.where(abs(m*x-y+c)/np.sqrt(m**2 + 1) < 1)
    x_h = np.sqrt(x[xy_pos]**2+(y[xy_pos]-c)**2-(m*x[xy_pos]-y[xy_pos]+c)**2/(m**2 + 1))
    y_h = -depth_image[xy_pos]*3.2
    removed_index = np.where(y_h>(np.mean(y_h)/2))
    x_h = x_h[removed_index]
    y_h = y_h[removed_index]
    bicop[xy_pos] = 0
    cv2.imshow('afsf',bicop)
    if np.mean(left)>np.mean(right):
        return x_h[60:len(x_h)-15], -y_h[60:len(y_h)-15]
    else:
        return x_h[15:len(x_h)-60], y_h[15:len(y_h)-60]
def crop_pointcloud_from_contour(depth_image, color_image, depth_frame, contours, count):
    for contour in contours:
        # Tạo mặt nạ từ contour
        mask = np.zeros_like(depth_image, dtype=np.uint8)
        cv2.drawContours(mask, [contour], -1, color=255, thickness=cv2.FILLED)

        # Áp dụng mặt nạ để lấy ROI từ depth và color image
        depth_roi = cv2.bitwise_and(depth_image, depth_image, mask=mask)
        color_roi = cv2.bitwise_and(color_image, color_image, mask=mask[:, :, np.newaxis])

        # Trích xuất thông số nội tại của camera
        intrinsics = depth_frame.profile.as_video_stream_profile().intrinsics

        # Nội suy điểm 3D từ ROI
        points = []
        colors = []
        for v in range(depth_roi.shape[0]):
            for u in range(depth_roi.shape[1]):
                if mask[v, u]:  # Chỉ lấy các pixel trong contour
                    depth_value = depth_roi[v, u]
                    if depth_value > 0:  # Loại bỏ giá trị không hợp lệ
                        depth_point = rs.rs2_deproject_pixel_to_point(
                            intrinsics, [u, v], depth_value
                        )
                        points.append(depth_point)
                        colors.append(color_roi[v, u] / 255.0)  # Chuẩn hóa màu sắc

        # Tạo đám mây điểm Open3D
        point_cloud = o3d.geometry.PointCloud()
        point_cloud.points = o3d.utility.Vector3dVector(np.array(points))
        point_cloud.colors = o3d.utility.Vector3dVector(np.array(colors))

        # Lưu đám mây điểm vào tệp PLY
        o3d.io.write_point_cloud(f"ply_file/cropped_pointcloud_contour_{count}.ply", point_cloud)
        count += 1
    return count

def ransac_line(x_h, y_h, max_iterations=100, threshold=1.0, min_inliers=10):
    x = np.copy(x_h)
    y = np.copy(y_h)
    best_model = None
    best_inliers = []
    n_points = len(x)
    
    for _ in range(max_iterations):
        # Randomly sample 2 points
        indices = np.random.choice(n_points, 2, replace=False)
        p1, p2 = np.array([x[indices[0]], y[indices[0]]]), np.array([x[indices[1]], y[indices[1]]])
        
        # Compute line parameters (y = mx + c)
        m = (p2[1] - p1[1]) / (p2[0] - p1[0])
        c = p1[1] - m * p1[0]
        
        # Calculate distances to the line
        distances = np.abs(m * x - y + c) / np.sqrt(m**2 + 1)
        
        # Determine inliers
        inliers = np.where(distances < threshold)[0]
        
        # Update the best model if this one has more inliers
        if len(inliers) > len(best_inliers) and len(inliers) >= min_inliers:
            best_model = (m, c)
            best_inliers = inliers
    
    return best_model, best_inliers
import numpy as np

def remove_outliers(data):
    data = np.array(data).reshape(-1, 1)
    X = np.arange(len(data)).reshape(-1, 1)  # Tạo chỉ số giả lập cho RANSAC

    # Tạo mô hình RANSAC
    ransac = make_pipeline(PolynomialFeatures(degree=1), RANSACRegressor())

    # Huấn luyện RANSAC
    ransac.fit(X, data)

    # Dự đoán giá trị phù hợp (inliers)
    inlier_mask = ransac.named_steps["ransacregressor"].inlier_mask_
    outliers_mask = ~inlier_mask

    # Kết quả
    filtered_data = data[inlier_mask].flatten()  # Dữ liệu sau khi loại bỏ nhiễu
    return filtered_data





