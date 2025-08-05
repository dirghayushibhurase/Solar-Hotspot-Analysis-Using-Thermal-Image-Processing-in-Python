import cv2
import numpy as np
import matplotlib.pyplot as plt
import tkinter as tk
from tkinter import filedialog
import csv
import os

# File dialog for image selection
root = tk.Tk()
root.withdraw()
imgname = filedialog.askopenfilename(title="Select Thermal Image", filetypes=[("Image Files", ".jpg;.jpeg;.png;.bmp;*.tiff")])
if not imgname:
    print("No image selected. Exiting.")
    exit()

# Load thermal image
image = cv2.imread(imgname)
if image is None:
    print("Error: Could not load image. Please check the file.")
    exit()
image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

# Convert to grayscale
gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

# Apply Gaussian blur to reduce noise
blurred = cv2.GaussianBlur(gray, (7, 7), 0)

# Enhance contrast using histogram equalization
enhanced = cv2.equalizeHist(blurred)

# Thresholding to detect bright regions (hotspots)
_, binary = cv2.threshold(enhanced, 200, 255, cv2.THRESH_BINARY)

# Find contours (hotspots)
contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

# Draw bounding boxes on original image
hotspot_img = image_rgb.copy()
hotspot_areas = []
hotspot_boxes = []
for cnt in contours:
    area = cv2.contourArea(cnt)
    if area > 100:
        x, y, w, h = cv2.boundingRect(cnt)
        cv2.rectangle(hotspot_img, (x, y), (x + w, y + h), (255, 0, 0), 2)
        hotspot_areas.append(area)
        hotspot_boxes.append((x, y, w, h))

# Calculate area of each hotspot
print("Detected Hotspot Areas (in pixels):")
total_image_area = image.shape[0] * image.shape[1]
total_hotspot_area = sum(hotspot_areas)
for i, area in enumerate(hotspot_areas):
    print(f"Hotspot {i+1}: {area:.2f} px")

# Hotspot statistics
if hotspot_areas:
    print(f"\nTotal Hotspots: {len(hotspot_areas)}")
    print(f"Average Hotspot Area: {np.mean(hotspot_areas):.2f} px")
    print(f"Largest Hotspot: {np.max(hotspot_areas):.2f} px")
    print(f"Smallest Hotspot: {np.min(hotspot_areas):.2f} px")
else:
    print("No significant hotspots detected.")

# Calculate and display the damage percentage
damage_percentage = (total_hotspot_area / total_image_area) * 100
print(f"\nTotal Solar Panel Damage: {damage_percentage:.2f}%")

# Export results to CSV
csv_filename = os.path.splitext(os.path.basename(imgname))[0] + "_hotspots.csv"
with open(csv_filename, 'w', newline='') as csvfile:
    writer = csv.writer(csvfile)
    writer.writerow(["Hotspot #", "Area (px)", "Bounding Box (x, y, w, h)"])
    for i, (area, box) in enumerate(zip(hotspot_areas, hotspot_boxes)):
        writer.writerow([i+1, f"{area:.2f}", box])
    writer.writerow([])
    writer.writerow(["Total Hotspots", len(hotspot_areas)])
    writer.writerow(["Total Damage (%)", f"{damage_percentage:.2f}"])
print(f"Results exported to {csv_filename}")

# Optionally save annotated image
save_img = input("Save annotated image? (y/n): ").strip().lower()
if save_img == 'y':
    out_imgname = os.path.splitext(os.path.basename(imgname))[0] + "_hotspots.png"
    cv2.imwrite(out_imgname, cv2.cvtColor(hotspot_img, cv2.COLOR_RGB2BGR))
    print(f"Annotated image saved as {out_imgname}")

# Display all stages
titles = ['Original', 'Grayscale', 'Blurred', 'Enhanced', 'Binary Mask', 'Hotspot Detection']
images = [image_rgb, gray, blurred, enhanced, binary, hotspot_img]

plt.figure(figsize=(15, 10))
for i in range(6):
    plt.subplot(2, 3, i + 1)
    if i == 1 or i == 2 or i == 3 or i == 4:
        plt.imshow(images[i], cmap='gray')
    else:
        plt.imshow(images[i])
    plt.title(titles[i])
    plt.axis('off')

plt.tight_layout()
plt.show()