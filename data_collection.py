import cv2
import os

# Ask user for label and how many videos to record
label = input("Enter the sign label (e.g., A, B, C): ").upper()
num_videos = int(input("How many video samples to record? "))

save_dir = os.path.join("videos", label)
os.makedirs(save_dir, exist_ok=True)

cap = cv2.VideoCapture(0)
frame_width = int(cap.get(3))
frame_height = int(cap.get(4))
fps = 20  # frames per second
duration = 3  # seconds per clip
frames_per_clip = fps * duration

print(f"\n🎥 Recording {num_videos} clips for label '{label}' ({duration}s each)")
print("Press 'q' to quit early.\n")

for vid_num in range(num_videos):
    out_path = os.path.join(save_dir, f"{label}_{vid_num}.mp4")
    out = cv2.VideoWriter(out_path,
                          cv2.VideoWriter_fourcc(*'mp4v'),
                          fps,
                          (frame_width, frame_height))

    print(f"▶ Recording video {vid_num+1}/{num_videos}...")
    frame_count = 0
    while frame_count < frames_per_clip:
        ret, frame = cap.read()
        if not ret:
            break
        frame = cv2.flip(frame, 1)
        out.write(frame)
        cv2.imshow("Video Capture", frame)
        frame_count += 1

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    out.release()
    print(f"✅ Saved {out_path}")

cap.release()
cv2.destroyAllWindows()
print("\n🎉 Collection complete!")
