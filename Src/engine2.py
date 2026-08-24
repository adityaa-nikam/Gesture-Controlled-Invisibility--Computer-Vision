import cv2
import mediapipe as mp
import numpy as np
import os
import threading
import subprocess
import urllib.request

# Check if legacy MediaPipe solutions (0.10.14 and earlier) are available
USE_LEGACY_MP = False
try:
    if hasattr(mp, "solutions") and hasattr(mp.solutions, "selfie_segmentation") and hasattr(mp.solutions, "hands"):
        USE_LEGACY_MP = True
except Exception:
    USE_LEGACY_MP = False


def _ensure_model(model_filename, download_url):
    """Ensure a model asset exists locally, downloading if necessary."""
    target_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "assets", "models")
    os.makedirs(target_dir, exist_ok=True)
    target_path = os.path.join(target_dir, model_filename)
    if not os.path.exists(target_path):
        if os.path.exists(model_filename):
            return model_filename
        print(f"Downloading {model_filename} for MediaPipe Tasks...")
        urllib.request.urlretrieve(download_url, target_path)
    return target_path


class HandWrapper:
    def __init__(self, landmarks):
        self.landmark = landmarks


class ResultsWrapper:
    def __init__(self, hand_landmarks_list):
        self.multi_hand_landmarks = [HandWrapper(lm) for lm in hand_landmarks_list] if hand_landmarks_list else None


# Try importing pygame, or fallback gracefully
try:
    os.environ['PYGAME_HIDE_SUPPORT_PROMPT'] = "1"
    import pygame
    HAS_PYGAME = True
except ImportError:
    HAS_PYGAME = False

try:
    import winsound
    HAS_WINSOUND = True
except ImportError:
    HAS_WINSOUND = False


class SoundManager:
    def __init__(self):
        self.enabled = False
        if HAS_PYGAME:
            try:
                pygame.mixer.quit()
                pygame.mixer.init(frequency=44100, size=-16, channels=2, buffer=256)
                self.enabled = True
            except Exception:
                try:
                    pygame.mixer.init()
                    self.enabled = True
                except Exception as e:
                    print("Pygame mixer init notice:", e)

        self.disappear_sound_path = self._find_sound(["wow_trimmed", "wow", "disappear"])
        self.reappear_sound_path = self._find_sound(["yeet_trimmed", "yeet", "reappear"])

        self.disappear_pg_sound = None
        self.reappear_pg_sound = None

        if self.enabled:
            if self.disappear_sound_path:
                try:
                    self.disappear_pg_sound = pygame.mixer.Sound(self.disappear_sound_path)
                    self.disappear_pg_sound.set_volume(1.0)
                    print(f"Loaded Instant Disappear sound: {os.path.basename(self.disappear_sound_path)}")
                except Exception as e:
                    print(f"Notice loading disappear sound ({self.disappear_sound_path}):", e)

            if self.reappear_sound_path:
                try:
                    self.reappear_pg_sound = pygame.mixer.Sound(self.reappear_sound_path)
                    self.reappear_pg_sound.set_volume(1.0)
                    print(f"Loaded Instant Reappear sound: {os.path.basename(self.reappear_sound_path)}")
                except Exception as e:
                    print(f"Notice loading reappear sound ({self.reappear_sound_path}):", e)

    def _find_sound(self, keywords):
        sounds_dir = os.path.join("assets", "sounds")
        if not os.path.exists(sounds_dir):
            return None

        files = os.listdir(sounds_dir)
        for kw in keywords:
            for filename in files:
                fname_lower = filename.lower()
                if any(fname_lower.endswith(ext) for ext in [".wav", ".mp3", ".ogg"]):
                    if kw.lower() in fname_lower:
                        return os.path.abspath(os.path.join(sounds_dir, filename))
        return None

    def play_disappear(self):
        print("[SOUND] Playing Disappear Sound (WOW)!")
        self._play_instant(self.disappear_pg_sound, self.disappear_sound_path)

    def play_reappear(self):
        print("[SOUND] Playing Reappear Sound (YEET)!")
        self._play_instant(self.reappear_pg_sound, self.reappear_sound_path)

    def _play_instant(self, pg_sound, sound_path):
        if not sound_path or not os.path.exists(sound_path):
            return

        # 1. Native Windows Multimedia API (0ms Latency, 100% Reliable on Windows)
        if HAS_WINSOUND and sound_path.endswith(".wav"):
            try:
                winsound.PlaySound(sound_path, winsound.SND_FILENAME | winsound.SND_ASYNC)
                return
            except Exception:
                pass

        # 2. Pygame Sound Buffer Player
        if self.enabled and pg_sound is not None:
            try:
                pg_sound.stop()
                pg_sound.set_volume(1.0)
                pg_sound.play()
                return
            except Exception:
                pass

        # 3. Pygame Music Player Backup
        if self.enabled:
            try:
                pygame.mixer.music.load(sound_path)
                pygame.mixer.music.set_volume(1.0)
                pygame.mixer.music.play()
                return
            except Exception:
                pass


class Ghost:
    def __init__(self):
        self.background = None
        self.previous_mask = None

        # Ghost state
        self.invisible = False
        self.alpha = 0.0
        self.sound_mgr = SoundManager()

        # Background capture settings
        self.background_frames = []
        self.capture_background = False
        self.background_count = 0
        self.total_background_frames = 90
        self.use_legacy = USE_LEGACY_MP
        if self.use_legacy:
            self.mp_selfie_segmentation = mp.solutions.selfie_segmentation
            self.segmenter = self.mp_selfie_segmentation.SelfieSegmentation(model_selection=1)
        else:
            from mediapipe.tasks.python import vision, BaseOptions
            model_path = _ensure_model(
                "selfie_segmenter.tflite",
                "https://storage.googleapis.com/mediapipe-models/image_segmenter/selfie_segmenter/float16/latest/selfie_segmenter.tflite"
            )
            options = vision.ImageSegmenterOptions(
                base_options=BaseOptions(model_asset_path=model_path),
                output_confidence_masks=True
            )
            self.segmenter = vision.ImageSegmenter.create_from_options(options)

    def store_background(self,frame,key):
        
        # Space to capture background
        if key == ord(" "):
            if not self.capture_background:
                self.background_frames = []
                self.background_count = 0
                self.capture_background = True
               

        # Capture multiple frames
        if self.capture_background:

            self.background_frames.append(
                frame.copy()
            )

            self.background_count += 1

            # Enough frames captured
            if self.background_count >= self.total_background_frames:

                # Convert list → NumPy array
                frames = np.array(
                    self.background_frames,
                    dtype=np.float32
                )

                # Average all frames
                self.background = np.mean(
                    frames,
                    axis=0
                ).astype(np.uint8)


                # Save background
                cv2.imwrite(
                    "background.jpg",
                    self.background
                )


                # Reset capture state
                self.background_frames = []
                self.capture_background = False
                self.background_count = 0




    def segmentation(self, frame, hand_results=None):
        h, w = frame.shape[:2]
        # Resize the frame
        small = cv2.resize(
            frame,
            (320,180),
            interpolation=cv2.INTER_AREA
        )

        # BGR → RGB
        rgb_frame = cv2.cvtColor(
            small,
            cv2.COLOR_BGR2RGB
        )

        # MediaPipe segmentation
        if self.use_legacy:
            result = self.segmenter.process(rgb_frame)
            raw_mask = result.segmentation_mask
        else:
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
            seg_res = self.segmenter.segment(mp_image)
            if seg_res and seg_res.confidence_masks:
                raw_mask = seg_res.confidence_masks[0].numpy_view()
                if raw_mask.ndim == 3 and raw_mask.shape[2] == 1:
                    raw_mask = raw_mask.squeeze(axis=2)
            else:
                raw_mask = None

        if raw_mask is None:
            if self.previous_mask is not None:
                return self.previous_mask

            return np.zeros(
                (h, w),
                dtype=np.float32
            )

        # Resize mask back to original
        mask = cv2.resize(
            raw_mask,
            (w, h),
            interpolation=cv2.INTER_LINEAR
        ).astype(np.float32)

        # Temporal Smoothing Before threshold
        if self.previous_mask is not None:

            mask = (
                0.6 * mask
                +
                0.4 * self.previous_mask
            )
            
        # Lower threshold
        _, hard = cv2.threshold(
            mask,
            0.25,
            1.0,
            cv2.THRESH_BINARY
        )

        # convert 0-1 to 0-255
        hard8 = (
            hard * 255
        ).astype(np.uint8)

        # creating kernel
        kernel = np.ones(
            (9,9),
            np.uint8
        )
        # fill holes and connect small gaps
        hard8 = cv2.morphologyEx(
            hard8,
            cv2.MORPH_CLOSE,
            kernel
        )
        # Expand the person mask
        hard8 = cv2.dilate(
            hard8,
            kernel,
            iterations=1
        )
        # Back to 0-1
        hard = (
            hard8.astype(np.float32) / 255.0
        )
        # Smooth the expanded mask
        mask = cv2.GaussianBlur(
            hard,
            (3,3),
            0
        )
        # Increase mask strength
        mask = np.clip(
            mask * 0.9,
            0,
            1
        ).astype(np.float32)

        # =====================================================
        # ADD HAND TO PERSON MASK
        # =====================================================

        if hand_results is not None:

            if hand_results.multi_hand_landmarks:

                hand_mask = np.zeros(
                    (h, w),
                    dtype=np.uint8
                )

                for hand_landmarks in hand_results.multi_hand_landmarks:

                    points = []

                    for landmark in hand_landmarks.landmark:

                        x = int(landmark.x * w)
                        y = int(landmark.y * h)

                        # Keep coordinates inside frame
                        x = max(0, min(x, w - 1))
                        y = max(0, min(y, h - 1))

                        points.append(
                            (x, y)
                        )

                    # Create convex hull around hand
                    points = np.array(
                        points,
                        dtype=np.int32
                    )

                    hull = cv2.convexHull(points)

                    cv2.fillConvexPoly(
                        hand_mask,
                        hull,
                        255
                    )

                # Slightly expand the hand area
                hand_kernel = np.ones(
                    (15, 15),
                    np.uint8
                )

                hand_mask = cv2.dilate(
                    hand_mask,
                    hand_kernel,
                    iterations=2
                )

                # Convert to 0-1
                hand_mask = (
                    hand_mask.astype(np.float32) / 255.0
                )

                # Merge hand with person mask
                mask = np.maximum(
                    mask,
                    hand_mask
                )


        # ==========================================
        # DISPLAY MASK
        # ==========================================

        mask_display = (
            mask * 255
        ).astype(np.uint8)

        #cv2.imshow(
        #    "Person Mask",
        #    mask_display
        #)


        # ==========================================
        # DETECTED PERSON
        # ==========================================

        person = cv2.bitwise_and(
            frame,
            frame,
            mask=mask_display
        )

        #cv2.imshow(
        #    "Detected Person",
        #    person
        #)

        # Return soft mask
        return mask

    def create_ghost(self, frame, soft_mask):

        # ==========================================
        # CHECK BACKGROUND
        # ==========================================

        if self.background is None:
            return


        # ==========================================
        # UPDATE GHOST ALPHA
        # ==========================================

        self.update_alpha()


        # ==========================================
        # BACKGROUND
        # ==========================================

        background = self.background

        if background.shape[:2] != frame.shape[:2]:

            background = cv2.resize(
                background,
                (
                    frame.shape[1],
                    frame.shape[0]
                )
            )

        # ==========================================
        # BACKGROUND EXPOSURE MATCHING
        # ==========================================

        background = self.match_background(
            frame,
            background,
            soft_mask
        )

        if self.alpha >= 0.97:
            effective_mask = np.minimum(
                soft_mask * 2.0,
                1
            )

        else:
            effective_mask = soft_mask
        
        # ==========================================
        # ALPHA MASK
        # ==========================================

        final_alpha = (
            effective_mask * self.alpha
        )

        final_alpha = (
            final_alpha[:, :, np.newaxis]
        )


        # ==========================================
        # COMPOSITE
        # ==========================================

        ghost = (
            frame.astype(np.float32)
            *
            (1.0 - final_alpha)
            +
            background.astype(np.float32)
            *
            final_alpha
        )


        # ==========================================
        # CONVERT TO UINT8
        # ==========================================

        ghost = np.clip(
            ghost,
            0,
            255
        ).astype(np.uint8)

        # Return ghost frame
        return ghost

    def toggle_ghost(self):
        self.invisible = not self.invisible

        if self.invisible:
            self.sound_mgr.play_disappear()
        else:
            self.sound_mgr.play_reappear()

        print(
            "Ghost Mode:",
            "ON" if self.invisible else "OFF"
        )

    def update_alpha(self):
        target = 1.0 if self.invisible else 0.0
        speed = 0.10

        if self.alpha < target:
            self.alpha = min(
                target,
                self.alpha + speed
            )

        elif self.alpha > target:
            self.alpha = max(
                target,
                self.alpha - speed
            )

    def match_background(self, frame, background, soft_mask):

        # Pixels that definitely belong to the background
        bg_area = soft_mask < 0.05

        if np.sum(bg_area) < 1000:
            return background

        # Current live background pixels
        current_pixels = frame[bg_area].astype(np.float32)

        # Stored background pixels
        stored_pixels = background[bg_area].astype(np.float32)

        # Calculate average difference
        difference = (
            np.mean(current_pixels, axis=0)
            -
            np.mean(stored_pixels, axis=0)
        )

        # Apply correction
        corrected = (
            background.astype(np.float32)
            +
            difference
        )

        corrected = np.clip(
            corrected,
            0,
            255
        ).astype(np.uint8)

        return corrected

    
class HandTracker:

    def __init__(self):
        self.use_legacy = USE_LEGACY_MP
        if self.use_legacy:
            self.mp_hands = mp.solutions.hands
            self.hands = self.mp_hands.Hands(
                static_image_mode = False,
                max_num_hands = 1,
                min_detection_confidence = 0.5,
                min_tracking_confidence = 0.5
            )
        else:
            from mediapipe.tasks.python import vision, BaseOptions
            model_path = _ensure_model(
                "hand_landmarker.task",
                "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task"
            )
            options = vision.HandLandmarkerOptions(
                base_options=BaseOptions(model_asset_path=model_path),
                num_hands=1,
                min_hand_detection_confidence=0.5,
                min_hand_presence_confidence=0.5,
                min_tracking_confidence=0.5
            )
            self.landmarker = vision.HandLandmarker.create_from_options(options)

    def process(self, frame):
        # converting BGR ---> RGB
        rgb_frame = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2RGB
        )

        if self.use_legacy:
            return self.hands.process(rgb_frame)
        else:
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
            res = self.landmarker.detect(mp_image)
            return ResultsWrapper(res.hand_landmarks)

    def get_pinch_distance(self, results):
        if not results or not results.multi_hand_landmarks:
            return None

        # Get first hand
        hand = results.multi_hand_landmarks[0]

        # Thumb tip = Landmark 4
        thumb_tip = hand.landmark[4]

        # Middle finger tip = Landmark 12
        middle_tip = hand.landmark[12]

        # Calculate distance
        distance = (
            (thumb_tip.x - middle_tip.x) ** 2
            +
            (thumb_tip.y - middle_tip.y) ** 2
        )**0.5

        return distance