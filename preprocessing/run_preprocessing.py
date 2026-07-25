import os
from preprocessing.features import extract_video_features

REAL_VIDEOS_DIR = "data/real"
SYNTHETIC_VIDEOS_DIR = "data/synthetic"
FEATURES_DIR = "data/features"
EVERY_N_FRAMES = 10  # representative-frame sampling stride for RGB/FFT/residual


def process_directory(video_dir, label):
    """
    Recursively process all .mp4 files under video_dir.
    Extract frames, compute FFT, residual maps, and optical flow.
    """
    for root, _, files in os.walk(video_dir):
        for f in files:
            if not f.endswith(".mp4"):
                continue

            video_path = os.path.join(root, f)

            # Create relative path so subfolder structure is preserved under features/
            rel_path = os.path.relpath(root, video_dir)
            base_name = os.path.splitext(f)[0]

            frame_dir = os.path.join(FEATURES_DIR, "frames", label, rel_path, base_name)
            fft_dir = os.path.join(FEATURES_DIR, "fft", label, rel_path, base_name)
            res_dir = os.path.join(FEATURES_DIR, "residuals", label, rel_path, base_name)
            flow_dir = os.path.join(FEATURES_DIR, "flow", label, rel_path, base_name)

            # Skip videos already fully processed (extract_video_features
            # handles one video atomically, so any saved frame means it
            # finished) - makes re-running after an interrupted run resume
            # instead of reprocessing everything from scratch.
            if os.path.isdir(frame_dir) and any(f.endswith(".jpg") for f in os.listdir(frame_dir)):
                continue

            print(f"\nProcessing {video_path}")
            extract_video_features(
                video_path, frame_dir, fft_dir, res_dir, flow_dir,
                every_n_frames=EVERY_N_FRAMES,
            )


if __name__ == "__main__":
    print("=== Starting Preprocessing Pipeline ===")
    os.makedirs(FEATURES_DIR, exist_ok=True)

    if os.path.exists(REAL_VIDEOS_DIR):
        process_directory(REAL_VIDEOS_DIR, "real")
    if os.path.exists(SYNTHETIC_VIDEOS_DIR):
        process_directory(SYNTHETIC_VIDEOS_DIR, "synthetic")

    print("\nPreprocessing complete. Features stored under data/features/")
