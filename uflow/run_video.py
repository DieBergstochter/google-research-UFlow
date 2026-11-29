
import os
import cv2
import gin
import numpy as np
import tensorflow as tf

from absl import app, flags
from uflow import uflow_main
from uflow.uflow_plotting import flow_to_rgb


FLAGS = flags.FLAGS


# --------------------------------------------------
# Input and output video paths
# --------------------------------------------------

flags.DEFINE_string(
    "video_path",
    "uflow/files/billiard_clip.mp4",
    "Path to input video."
)

flags.DEFINE_string(
    "output_path",
    "uflow/billiards_flow_side_by_side.mp4",
    "Path to side-by-side output video."
)

flags.DEFINE_string(
    "flow_output_path",
    "uflow/billiards_flow_only.mp4",
    "Path to optical-flow-only video."
)


# --------------------------------------------------
# Main function
# --------------------------------------------------

def main(argv):
    del argv

    print("Initializing UFlow...")

    # Load the same configuration used during training.
    gin.parse_config_files_and_bindings(
        FLAGS.config_file,
        FLAGS.gin_bindings
    )

    # Create the original UFlow model.
    uflow = uflow_main.create_uflow()

    # Restore trained weights.
    print("Restoring checkpoint:", FLAGS.checkpoint_dir)
    uflow.restore()

    # --------------------------------------------------
    # Open input video
    # --------------------------------------------------

    if not os.path.exists(FLAGS.video_path):
        raise FileNotFoundError(
            "Video not found: " + FLAGS.video_path
        )

    cap = cv2.VideoCapture(FLAGS.video_path)

    if not cap.isOpened():
        raise RuntimeError("Could not open input video.")

    fps = cap.get(cv2.CAP_PROP_FPS)

    if fps <= 0:
        fps = 25.0

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    print("Video resolution:", width, "x", height)
    print("Video FPS:", fps)
    print(
        "Inference resolution:",
        FLAGS.height,
        "x",
        FLAGS.width
    )

    # --------------------------------------------------
    # Create output directories
    # --------------------------------------------------

    for path in [
        FLAGS.output_path,
        FLAGS.flow_output_path
    ]:
        directory = os.path.dirname(
            os.path.abspath(path)
        )
        os.makedirs(directory, exist_ok=True)

    # --------------------------------------------------
    # Create video writers
    # --------------------------------------------------

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")

    side_writer = cv2.VideoWriter(
        FLAGS.output_path,
        fourcc,
        fps,
        (width * 2, height)
    )

    flow_writer = cv2.VideoWriter(
        FLAGS.flow_output_path,
        fourcc,
        fps,
        (width, height)
    )

    if not side_writer.isOpened():
        raise RuntimeError(
            "Could not create side-by-side output video."
        )

    if not flow_writer.isOpened():
        raise RuntimeError(
            "Could not create flow-only output video."
        )

    # --------------------------------------------------
    # Read first frame
    # --------------------------------------------------

    ret, previous_bgr = cap.read()

    if not ret:
        raise RuntimeError(
            "Input video contains no readable frames."
        )

    frame_count = 0

    print("\nStarting optical flow inference...")

    # --------------------------------------------------
    # Process consecutive frame pairs
    # --------------------------------------------------

    while True:

        ret, current_bgr = cap.read()

        if not ret:
            break

        # OpenCV uses BGR.
        # UFlow receives RGB.

        previous_rgb = cv2.cvtColor(
            previous_bgr,
            cv2.COLOR_BGR2RGB
        )

        current_rgb = cv2.cvtColor(
            current_bgr,
            cv2.COLOR_BGR2RGB
        )

        # Convert uint8 images to float32 [0, 1].

        image1 = tf.image.convert_image_dtype(
            tf.convert_to_tensor(previous_rgb),
            tf.float32
        )

        image2 = tf.image.convert_image_dtype(
            tf.convert_to_tensor(current_rgb),
            tf.float32
        )

        # --------------------------------------------------
        # Predict optical flow
        # --------------------------------------------------

        flow = uflow.infer(
            image1,
            image2,
            input_height=FLAGS.height,
            input_width=FLAGS.width
        )

        flow = flow.numpy()

        # --------------------------------------------------
        # Optical flow diagnostics
        # --------------------------------------------------

        # Remove batch dimension if present.
        flow_stats = (
            flow[0] if flow.ndim == 4 else flow
        )

        # Extract horizontal and vertical flow.
        u = flow_stats[..., 0]
        v = flow_stats[..., 1]

        # Calculate motion magnitude.
        magnitude = np.sqrt(u**2 + v**2)

        # Print diagnostics for first 3 frame pairs.
        if frame_count < 3:

            print("\n--------------------------------")
            print(
                "OPTICAL FLOW DIAGNOSTICS - PAIR",
                frame_count + 1
            )
            print("--------------------------------")

            print("Flow shape:", flow.shape)

            print("\nHorizontal flow (u):")
            print("Min:", np.nanmin(u))
            print("Max:", np.nanmax(u))
            print("Mean:", np.nanmean(u))

            print("\nVertical flow (v):")
            print("Min:", np.nanmin(v))
            print("Max:", np.nanmax(v))
            print("Mean:", np.nanmean(v))

            print("\nMotion magnitude:")
            print("Mean:", np.nanmean(magnitude))
            print("Median:", np.nanmedian(magnitude))
            print(
                "95th percentile:",
                np.nanpercentile(magnitude, 95)
            )

            print("--------------------------------\n")

        # --------------------------------------------------
        # Convert optical flow into colour visualization
        # --------------------------------------------------

        flow_rgb = flow_to_rgb(flow)

        flow_bgr = cv2.cvtColor(
            np.clip(
                flow_rgb * 255,
                0,
                255
            ).astype(np.uint8),
            cv2.COLOR_RGB2BGR
        )

        # --------------------------------------------------
        # Combine original frame and optical flow
        # --------------------------------------------------

        combined = np.hstack([
            previous_bgr,
            flow_bgr
        ])

        side_writer.write(combined)
        flow_writer.write(flow_bgr)

        # Update frame count.
        frame_count += 1

        if frame_count % 20 == 0:
            print(
                "Processed frame pairs:",
                frame_count
            )

        # Current frame becomes previous frame.
        previous_bgr = current_bgr

    # --------------------------------------------------
    # Release resources
    # --------------------------------------------------

    cap.release()
    side_writer.release()
    flow_writer.release()

    print("\n================================")
    print("INFERENCE COMPLETED!")
    print("================================")

    print("Frame pairs processed:", frame_count)

    print(
        "Side-by-side video:",
        FLAGS.output_path
    )

    print(
        "Flow-only video:",
        FLAGS.flow_output_path
    )


if __name__ == "__main__":
    app.run(main)
