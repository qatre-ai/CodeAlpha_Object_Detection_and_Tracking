#!/usr/bin/env python3
"""
=============================================================================
 Real-Time Object Detection & Tracking System
 CodeAlpha Internship — Task 4
=============================================================================

 Architecture:
   ┌─────────────┐    ┌─────────────┐    ┌──────────────┐    ┌────────────┐
   │  Video Source │───▶│   YOLOv8    │───▶│  Deep SORT   │───▶│  Annotated  │
   │ (Webcam/MP4) │    │  Detection  │    │  Tracking    │    │   Output    │
   └─────────────┘    └─────────────┘    └──────────────┘    └────────────┘

 Author : CodeAlpha Intern
 Date   : 2026-05-23
=============================================================================
"""

import os
import time
import cv2
import numpy as np
from ultralytics import YOLO
from deep_sort_realtime.deepsort_tracker import DeepSort


class ObjectTracker:
    """
    Encapsulates the entire real-time object detection and tracking pipeline.

    This class combines YOLOv8 for per-frame object detection with Deep SORT
    for multi-object tracking across frames, producing annotated video output
    with bounding boxes, class labels, tracking IDs, confidence scores, and
    a real-time FPS counter.

    Parameters
    ----------
    source : int or str
        Video source. Use 0 (or any camera index) for the default webcam,
        or provide a file path to an .mp4 / .avi video file.
    confidence_threshold : float
        Minimum detection confidence to keep a YOLO prediction. Detections
        below this threshold are discarded before being sent to the tracker.
    model_name : str
        YOLOv8 model weights file. Defaults to 'yolov8n.pt' (Nano), the
        fastest model in the YOLOv8 family, ideal for real-time use.
    """

    # ------------------------------------------------------------------
    #  COCO class names that ship with the pre-trained YOLOv8 model.
    #  Ultralytics exposes these via model.names, but we also define them
    #  here as a fallback / for easy reference.
    # ------------------------------------------------------------------
    COCO_CLASSES = [
        "person", "bicycle", "car", "motorcycle", "airplane",
        "bus", "train", "truck", "boat", "traffic light",
        "fire hydrant", "stop sign", "parking meter", "bench", "bird",
        "cat", "dog", "horse", "sheep", "cow",
        "elephant", "bear", "zebra", "giraffe", "backpack",
        "umbrella", "handbag", "tie", "suitcase", "frisbee",
        "skis", "snowboard", "sports ball", "kite", "baseball bat",
        "baseball glove", "skateboard", "surfboard", "tennis racket",
        "bottle", "wine glass", "cup", "fork", "knife",
        "spoon", "bowl", "banana", "apple", "sandwich",
        "orange", "broccoli", "carrot", "hot dog", "pizza",
        "donut", "cake", "chair", "couch", "potted plant",
        "bed", "dining table", "toilet", "tv", "laptop",
        "mouse", "remote", "keyboard", "cell phone", "microwave",
        "oven", "toaster", "sink", "refrigerator", "book",
        "clock", "vase", "scissors", "teddy bear", "hair drier",
        "toothbrush",
    ]

    # ------------------------------------------------------------------
    #  A curated palette of 20 distinct BGR colors for visual variety
    #  when drawing bounding boxes for different track IDs.
    # ------------------------------------------------------------------
    COLORS = [
        (255,  89,   0), (  0, 255,  89), ( 89,   0, 255), (255, 255,   0),
        (  0, 255, 255), (255,   0, 255), (128, 255,   0), (  0, 128, 255),
        (255, 128,   0), (128,   0, 255), (  0, 255, 128), (255,   0, 128),
        ( 64, 255,  64), ( 64,  64, 255), (255,  64,  64), (192, 192,   0),
        (192,   0, 192), (  0, 192, 192), (128, 128, 255), (255, 128, 128),
    ]

    def __init__(
        self,
        source: int | str = 0,
        confidence_threshold: float = 0.5,
        model_name: str = "yolov8n.pt",
    ) -> None:
        """Initialise the ObjectTracker with model, tracker, and video source."""

        # ---------- Store configuration ----------
        self.source = source
        self.confidence_threshold = confidence_threshold
        self.model_name = model_name

        # ---------- Load YOLOv8 model ----------
        # ultralytics automatically downloads the weights file from its
        # GitHub releases if it is not found locally.
        print(f"[INFO] Loading YOLOv8 model: {self.model_name} ...")
        try:
            self.model = YOLO(self.model_name)
        except Exception as exc:
            raise RuntimeError(
                f"Failed to load YOLO model '{self.model_name}'. "
                f"Ensure the model name is correct and you have internet "
                f"access for the first download. Original error: {exc}"
            ) from exc

        # Expose the class-name dictionary from the loaded model for
        # accurate label lookups.
        self.class_names = self.model.names
        print(f"[INFO] Model loaded. Detecting {len(self.class_names)} classes.")

        # ---------- Initialise Deep SORT tracker ----------
        # embedder: offloads Re-ID feature extraction to a lightweight
        #   Torch model bundled inside deep-sort-realtime.
        # max_age: number of consecutive frames a track survives without
        #   a matching detection before being marked as lost / deleted.
        # n_init: number of consecutive frames a new track must be
        #   confirmed before it is promoted from 'tentative' to 'confirmed'.
        #   Lower values = faster ID assignment but slightly more fragile.
        print("[INFO] Initialising Deep SORT tracker ...")
        self.tracker = DeepSort(
            max_age=30,          # Keep a track alive for up to 30 missed frames
            n_init=3,            # Confirm a track after 3 consecutive hits
            nn_budget=100,       # Max feature vectors stored per track for matching
            embedder="mobilenet",# Lightweight CNN for Re-ID appearance features
            half=True,           # Use FP16 on GPU for faster embedding computation
        )
        print("[INFO] Deep SORT tracker ready.")

        # ---------- Open video source ----------
        # Validate file-based sources before opening.
        if isinstance(self.source, str) and not self.source.isdigit():
            if not os.path.isfile(self.source):
                raise FileNotFoundError(
                    f"Video file not found: '{self.source}'. "
                    f"Please verify the path and try again."
                )

        self.cap = cv2.VideoCapture(self.source)
        if not self.cap.isOpened():
            raise IOError(
                f"Cannot open video source: {self.source}. "
                f"For webcams, ensure the camera is connected and not in use "
                f"by another application. For files, verify the codec support."
            )

        # Read one frame to determine resolution (useful for diagnostics).
        ret, frame = self.cap.read()
        if ret and frame is not None:
            h, w = frame.shape[:2]
            print(f"[INFO] Video source opened — resolution: {w}x{h}")
        else:
            print("[WARN] Could not read the first frame from the source.")

        # Reset capture to the beginning so we don't skip frame 0.
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

        # ---------- FPS bookkeeping ----------
        self._prev_time = time.time()   # Timestamp of the previous frame
        self._fps = 0.0                 # Smoothed FPS value

    # ------------------------------------------------------------------ #
    #                       CORE PROCESSING PIPELINE                      #
    # ------------------------------------------------------------------ #

    def process_frame(self, frame: np.ndarray):
        """
        Run the detection-then-tracking pipeline on a single BGR frame.

        Workflow
        -------
        1.  Run YOLOv8 inference on the frame.
        2.  Filter detections by the configured confidence threshold.
        3.  Format the surviving detections as a list compatible with
            Deep SORT:  [ [ [x_min, y_min, w, h], confidence, class_id ], ... ]
        4.  Feed the formatted detections into Deep SORT and receive back
            a list of confirmed tracks with assigned IDs.

        Parameters
        ----------
        frame : np.ndarray
            A single BGR image (as returned by cv2.VideoCapture.read()).

        Returns
        -------
        list
            Deep SORT track outputs. Each element is a tuple-like object:
            ( [x_min, y_min, x_max, y_max], track_id, confidence, class_id )
        """
        # ---- Step 1: YOLOv8 detection ----
        # verbose=False suppresses the per-image printout from ultralytics.
        results = self.model(frame, verbose=False)

        # ---- Step 2 & 3: Filter + format for Deep SORT ----
        # Deep SORT expects each detection as:
        #   ( [left, top, width, height], confidence, class_int )
        detections_for_tracker = []

        # results is a list (one element per image in the batch).
        for result in results:
            # result.boxes holds all detected bounding boxes for this image.
            boxes = result.boxes
            if boxes is None or len(boxes) == 0:
                continue

            # Extract numpy arrays for vectorised operations.
            xyxy = boxes.xyxy.cpu().numpy()   # Shape: (N, 4) — x_min, y_min, x_max, y_max
            confs = boxes.conf.cpu().numpy()   # Shape: (N,)   — confidence scores
            cls   = boxes.cls.cpu().numpy()    # Shape: (N,)   — class indices

            for i in range(len(xyxy)):
                # ---- Confidence gate ----
                if confs[i] < self.confidence_threshold:
                    continue

                # ---- Convert xyxy → xywh (top-left + width/height) ----
                # Deep SORT's update() method uses the xywh format for
                # bounding-box input. We derive it from YOLO's xyxy output.
                x_min, y_min, x_max, y_max = xyxy[i]
                w = x_max - x_min
                h = y_max - y_min

                # Guard against degenerate boxes (zero width/height).
                if w <= 0 or h <= 0:
                    continue

                bbox_xywh = [float(x_min), float(y_min), float(w), float(h)]
                detections_for_tracker.append(
                    (bbox_xywh, float(confs[i]), int(cls[i]))
                )

        # ---- Step 4: Update Deep SORT ----
        # The tracker takes the raw detections + the current frame (for
        # appearance embedding) and returns a list of active tracks.
        tracks = self.tracker.update_tracks(detections_for_tracker, frame=frame)

        # Keep only *confirmed* tracks — tentative ones haven't survived
        # the n_init threshold yet and are unreliable.
        confirmed_tracks = [t for t in tracks if t.is_confirmed()]

        return confirmed_tracks

    # ------------------------------------------------------------------ #
    #                        VISUALISATION HELPERS                        #
    # ------------------------------------------------------------------ #

    def _get_color(self, track_id) -> tuple:
        """
        Return a deterministic BGR color for a given track ID.
        Handles both integer and string (UUID) track IDs safely.
        """
        # اگر آیدی از نوع رشته (مثل UUID) بود، با هش کردن آن را به عدد تبدیل می‌کنیم
        numeric_id = abs(hash(track_id)) if isinstance(track_id, str) else int(track_id)
        return self.COLORS[numeric_id % len(self.COLORS)]

    def draw_annotations(
        self,
        frame: np.ndarray,
        tracks: list,
    ) -> np.ndarray:
        """
        Draw bounding boxes, labels, and tracking IDs on the frame.

        Each confirmed track is annotated with:
          - A coloured bounding box.
          - A filled label background strip at the top of the box showing:
              "ClassName  ID:<track_id>  <conf>%"

        Parameters
        ----------
        frame : np.ndarray
            The original BGR frame.
        tracks : list
            Confirmed Deep SORT tracks returned by process_frame().

        Returns
        -------
        np.ndarray
            The annotated frame (drawn in-place for efficiency).
        """
        for track in tracks:
            # Deep SORT provides the bounding box in [x_min, y_min, x_max, y_max].
            bbox = track.to_tlbr()  # top-left / bottom-right format
            track_id = track.track_id
            # The detection that was associated with this track carries
            # the original YOLO confidence and class.
            # The detection that was associated with this track carries
            # the original YOLO confidence and class.
            # FIX: Deep SORT uses properties (det_class, det_conf), not methods.
            det_class = getattr(track, 'det_class', 0)
            confidence = getattr(track, 'det_conf', 0.0)

            # If confidence is None, use a placeholder.
            if confidence is None:
                confidence = 0.0

            # Class index
            class_id = det_class if isinstance(det_class, int) else 0
            class_name = self.class_names.get(class_id, f"cls_{class_id}")

            # ---- Extract integer coordinates ----
            x1, y1, x2, y2 = map(int, bbox)

            # Clamp coordinates to frame boundaries to prevent OpenCV errors.
            h_frame, w_frame = frame.shape[:2]
            x1 = max(0, min(x1, w_frame - 1))
            y1 = max(0, min(y1, h_frame - 1))
            x2 = max(0, min(x2, w_frame - 1))
            y2 = max(0, min(y2, h_frame - 1))

            # ---- Draw bounding box ----
            color = self._get_color(track_id)
            thickness = 2
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness)

            # ---- Build and draw label ----
            label = f"{class_name}  ID:{track_id}  {confidence:.1%}"

            # Choose a legible font scale based on box width.
            font_scale = max(0.4, min(0.7, (x2 - x1) / 200.0))
            font_thickness = 1
            font_face = cv2.FONT_HERSHEY_SIMPLEX

            # Measure the label text size to draw a filled background.
            (text_w, text_h), baseline = cv2.getTextSize(
                label, font_face, font_scale, font_thickness
            )

            # Background rectangle just above the bounding box.
            bg_y1 = max(0, y1 - text_h - baseline - 6)
            bg_y2 = y1
            cv2.rectangle(
                frame,
                (x1, bg_y1),
                (x1 + text_w + 4, bg_y2),
                color,
                thickness=-1,   # Filled rectangle
            )

            # Label text in white for contrast against the coloured background.
            cv2.putText(
                frame,
                label,
                (x1 + 2, y1 - baseline - 2),
                font_face,
                font_scale,
                (255, 255, 255),   # White text
                font_thickness,
                cv2.LINE_AA,
            )

        return frame

    def _draw_fps(self, frame: np.ndarray) -> np.ndarray:
        """
        Calculate and overlay the current FPS on the top-left corner.

        We use an exponential moving average for smoothness so the number
        doesn't jitter annoyingly on screen.

        Parameters
        ----------
        frame : np.ndarray
            The BGR frame to annotate.

        Returns
        -------
        np.ndarray
            The frame with FPS overlay.
        """
        current_time = time.time()
        instant_fps = 1.0 / (current_time - self._prev_time) if (current_time - self._prev_time) > 0 else 0
        self._prev_time = current_time

        # Exponential moving average (α = 0.1) for a stable readout.
        self._fps = 0.9 * self._fps + 0.1 * instant_fps

        fps_text = f"FPS: {self._fps:.1f}"
        cv2.putText(
            frame,
            fps_text,
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (0, 255, 0),   # Green text
            2,
            cv2.LINE_AA,
        )
        return frame

    # ------------------------------------------------------------------ #
    #                           MAIN RUN LOOP                             #
    # ------------------------------------------------------------------ #

    def run(self) -> None:
        """
        Execute the main video processing loop.

        The loop performs the following on each frame:
          1. Read a frame from the video source.
          2. Process the frame through YOLOv8 + Deep SORT.
          3. Draw all annotations (boxes, labels, IDs).
          4. Overlay the real-time FPS counter.
          5. Display the annotated frame in an OpenCV window.
          6. Check for the 'q' key press to exit cleanly.

        Upon exit (either 'q' press or end of video), all resources are
        properly released.
        """
        print("[INFO] Starting real-time tracking loop ...")
        print("[INFO] Press 'q' to quit.\n")

        # Window name constant
        WINDOW_NAME = "Object Detection & Tracking — YOLOv8 + Deep SORT"

        frame_count = 0

        while True:
            # ---- Read the next frame ----
            ret, frame = self.cap.read()

            # If the frame was not read successfully, we've either hit
            # the end of the video file or lost the camera feed.
            if not ret:
                print("[INFO] End of video stream or cannot read frame.")
                break

            frame_count += 1

            # ---- Process: detect + track ----
            try:
                tracks = self.process_frame(frame)
            except Exception as exc:
                print(f"[ERROR] Processing failed on frame {frame_count}: {exc}")
                tracks = []   # Graceful degradation — display the raw frame.

            # ---- Annotate ----
            frame = self.draw_annotations(frame, tracks)
            frame = self._draw_fps(frame)

            # ---- Display ----
            cv2.imshow(WINDOW_NAME, frame)

            # ---- Key check: exit on 'q' (wait 1 ms for non-blocking) ----
            if cv2.waitKey(1) & 0xFF == ord("q"):
                print("[INFO] 'q' pressed — exiting tracking loop.")
                break

        # ---- Cleanup ----
        self._cleanup()

    def _cleanup(self) -> None:
        """
        Release all held resources: the video capture handle and any
        OpenCV windows. Called automatically at the end of run().
        """
        print("[INFO] Releasing resources ...")
        if self.cap is not None and self.cap.isOpened():
            self.cap.release()
        cv2.destroyAllWindows()
        print("[INFO] Cleanup complete. Goodbye!")


# ====================================================================== #
#                              ENTRY POINT                                #
# ====================================================================== #

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Real-Time Object Detection & Tracking — CodeAlpha Task 4"
    )
    parser.add_argument(
        "--source",
        type=str,
        default="0",
        help=(
            "Video source: pass 0 for the default webcam, or the path to "
            "a video file (e.g. video.mp4). Default: 0 (webcam)."
        ),
    )
    parser.add_argument(
        "--confidence",
        type=float,
        default=0.5,
        help="Minimum detection confidence threshold (0.0–1.0). Default: 0.5",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="yolov8n.pt",
        help="YOLOv8 model weights file. Default: yolov8n.pt (fastest)",
    )
    args = parser.parse_args()

    # Parse source: if it's a digit string like "0", treat it as a webcam index.
    source = int(args.source) if args.source.isdigit() else args.source

    # ---- Instantiate and run ----
    try:
        tracker = ObjectTracker(
            source=source,
            confidence_threshold=args.confidence,
            model_name=args.model,
        )
        tracker.run()
    except FileNotFoundError as fnf_err:
        print(f"\n[ERROR] {fnf_err}")
    except IOError as io_err:
        print(f"\n[ERROR] {io_err}")
    except KeyboardInterrupt:
        print("\n[INFO] Interrupted by user (Ctrl+C). Exiting.")
    except Exception as unexpected_err:
        print(f"\n[ERROR] Unexpected error: {unexpected_err}")
        raise
