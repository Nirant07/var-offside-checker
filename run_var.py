from pick_frame import find_kick_frame
from offside_frame import main as check_offside

video_path = "clip.mp4"
extracted_frame = "sample_frame.jpg"

# Step 1: Automatically find and save the kick-point frame
find_kick_frame(video_path, output_frame=extracted_frame)

# Step 2: Run the offside check & calibration on that exact frame
check_offside(extracted_frame)