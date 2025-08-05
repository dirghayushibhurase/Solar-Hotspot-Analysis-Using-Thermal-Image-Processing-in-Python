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