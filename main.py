import pyrealsense2 as rs
import numpy as np
import cv2
from ultralytics import YOLO
from lib4_c_s_o_e_pcopy import *
import matplotlib.pyplot as plt

# Initialize RealSense pipeline
pipeline = rs.pipeline()
config = rs.config()

# Configure RealSense streamsq
config.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 30)
config.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)

# Start streaming
profile = pipeline.start(config)
depth_sensor = profile.get_device().first_depth_sensor()
depth_scale = depth_sensor.get_depth_scale()
# print("Depth Scale is:", depth_scale)

clipping_distance_in_meters = 1  # 1 meter
clipping_distance = clipping_distance_in_meters / depth_scale

align_to = rs.stream.color
align = rs.align(align_to)

# Load YOLO model
model = YOLO("weights/best_seg_150.onnx",task='segment')
count=0
c_full=0
data_numbers = []
try:
    while True:
        
        # Get and align frames
        frames = pipeline.wait_for_frames()
        aligned_frames = align.process(frames)
        depth_frame = aligned_frames.get_depth_frame()
        color_frame = aligned_frames.get_color_frame()

        if not depth_frame or not color_frame:
            continue

        # Convert frames to numpy arrays
        depth_image = np.asanyarray(depth_frame.get_data())
        print('shape',depth_image.shape)
        color_image = np.asanyarray(color_frame.get_data())
        raw_color_image = np.copy(color_image)
        raw_depth_image = np.copy(depth_image)


        # Perform object detection with YOLO
        results = model.predict(source=color_image,show=False)
        binary_list = []
        depth_list = []
        # Parse and display results
        bolt_data = []
        for result in results:
            if result.masks is not None:
                masks = result.masks.data.cpu().numpy()  # Convert masks to numpy arrays
                for mask, box in zip(masks, result.boxes):
                    #mask
                    x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                    binary_mask = (mask * 255).astype(np.uint8)
                    binary_mask = binary_mask[80:-80]
                    cropped_mask = binary_mask[y1:y2, x1:x2]
                    cropped_depth_mask = raw_depth_image[y1:y2, x1:x2]
                    x_h,y_h = find_x_y_height(cropped_mask,cropped_depth_mask)
                    model_rs, inliers = ransac_line(x_h, y_h)

                    if model_rs:
                        m, c = model_rs
                        angle = np.arctan(m) * 180 / np.pi  # Inclined angle in degrees
                    
                    

                    #box
                    conf = box.conf[0]  # Confidence score
                    cls = int(box.cls[0])  # Class ID
                    label = f"{model.names[cls]} {conf:.2f}"
                    labels = label.split(' ')
                    cv2.rectangle(color_image, (x1, y1), (x2, y2), (0, 255, 0), 2)
                    # cv2.putText(color_image,f"{angle:.2f}", (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
                    if len(data_numbers)>50:
                        data_numbers = data_numbers[1:]
                        data_numbers.append(angle)
                        cleared_data = remove_outliers(data_numbers)
                        mean = np.mean(cleared_data)
                        cv2.putText(color_image,f"{mean:.2f}", (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
                    else:
                        data_numbers.append(angle)
        

        # Display depth and color frames
        depth_colormap = cv2.applyColorMap(cv2.convertScaleAbs(depth_image, alpha=0.03), cv2.COLORMAP_JET)
        images = np.hstack((color_image, depth_colormap))
        cv2.imshow('RealSense Object seg', images)
        
        key=cv2.waitKey(1)

        if key & 0xFF == ord('s'):  # Press 's' to save
            count=crop_pointcloud(depth_image,raw_color_image,depth_frame,results,count)
            break
        # Break loop on 'q'
        elif key & 0xFF == ord('c'):
            print('capture')
            capture(results,raw_color_image)
        elif key & 0xFF == ord('q'):
            break
        elif key & 0xFF == ord('f'):
            c_full=capture_full(c_full,color_image)
        elif key & 0xFF == ord('d'):
            # Sau khi lấy mask từ YOLO
            contours = []
            for mask in masks:
                mask_uint8 = (mask * 255).astype(np.uint8)
                mask_uint8 = mask_uint8[80:-80]
                contour, _ = cv2.findContours(mask_uint8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                contours.extend(contour)

            # Gọi hàm trích xuất đám mây điểm từ contour
            count = crop_pointcloud_from_contour(depth_image, color_image, depth_frame, contours, count)

finally:
    pipeline.stop()
    cv2.destroyAllWindows()


angle = np.arctan(m) * 180 / np.pi  # Inclined angle in degrees
x_line = np.linspace(min(x_h), max(x_h), 500)
y_line = m * x_line + c

# Plot
plt.scatter(x_h, y_h, color="gray", label="Data Points")
plt.scatter(x_h[inliers], y_h[inliers], color="green", label="Inliers")
plt.plot(x_line, y_line, color="red", label=f"Line (m={m:.2f}, c={c:.2f})")
plt.title(f"Line Inclined Angle: {angle:.2f}°")
plt.xlabel("X")
plt.ylabel("Y")
plt.legend()
plt.grid()
plt.show()


