import os
import glob
import cv2

current_path = os.path.dirname(__file__)
raw_path = os.path.join(current_path, 'raw_data')
resized_path = os.path.join(current_path, 'resized_data')
os.makedirs(resized_path, exist_ok=True)

dirs = glob.glob(os.path.join(raw_path, '*'))
files = []
for d in dirs:
    files.extend(glob.glob(os.path.join(d, '*')))

for i, file in enumerate(files):
    cap = cv2.VideoCapture(file)
    if not cap.isOpened():
        print(f"Failed to open {file}")
        continue
    
    # Prepare output filename and video writer
    out_file = os.path.join(resized_path, f"{i}.mp4")
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    
    # Get original fps (or fallback to 20)
    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps == 0:
        fps = 20
    
    out = cv2.VideoWriter(out_file, fourcc, fps, (256, 256))
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        resized_frame = cv2.resize(frame, (256, 256))
        out.write(resized_frame)
    
    cap.release()
    out.release()
    print(f"Processed {file} -> {out_file}")
