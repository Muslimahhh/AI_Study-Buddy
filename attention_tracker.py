import cv2
import mediapipe as mp
import time
import pygame
import threading
import pathlib

# Global flag so we initialise the mixer only once
_alert_initialized = False


def play_alert() -> None:
    """
    Play a short alert sound in a background thread.
    Looks for beep.mp3 in the same folder as this script.
    """
    global _alert_initialized

    try:
        if not _alert_initialized:
            pygame.mixer.init()
            _alert_initialized = True

        script_dir = pathlib.Path(__file__).resolve().parent
        beep_path = script_dir / "beep.mp3"

        if not beep_path.exists():
            print("[Audio warning] beep.mp3 not found next to attention_tracker.py")
            return

        pygame.mixer.music.load(str(beep_path))
        pygame.mixer.music.play()
    except Exception as e:
        print(f"[Audio error] {e}")


def run_attention_tracker() -> None:
    """
    Run the attention tracking loop using webcam and MediaPipe Face Mesh.
    Opens a window titled 'Attention Tracker'. Press ESC to exit.
    """
    cv2.namedWindow("Attention Tracker", cv2.WINDOW_NORMAL)

    mp_face_mesh = mp.solutions.face_mesh
    face_mesh = mp_face_mesh.FaceMesh(
        max_num_faces=1,
        refine_landmarks=True,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    )

    mp_drawing = mp.solutions.drawing_utils
    drawing_spec = mp_drawing.DrawingSpec(thickness=1, circle_radius=1)

    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("Could not open camera.")
        face_mesh.close()
        return

    focus_start = None
    distraction_start = None
    focus_duration = 0.0
    distraction_duration = 0.0
    distraction_threshold = 20  # seconds of sustained distraction before alert

    alert_played_for_current_distraction = False
    lost_eye_counter = 0
    max_eye_loss_tolerance = 5  # allow short eye loss (blink or quick glance)

    try:
        while cap.isOpened():
            success, frame = cap.read()
            if not success:
                print("Camera error.")
                break

            frame = cv2.flip(frame, 1)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = face_mesh.process(rgb)

            h, w, _ = frame.shape
            focused = False

            if results.multi_face_landmarks:
                landmarks = results.multi_face_landmarks[0].landmark

                def get_x(i):
                    return landmarks[i].x

                def get_y(i):
                    return landmarks[i].y

                outer_x = get_x(33)
                inner_x = get_x(133)
                upper_y = get_y(159)
                lower_y = get_y(145)
                iris_x = get_x(468)
                iris_y = get_y(468)

                eye_width = abs(inner_x - outer_x)
                eye_height = abs(upper_y - lower_y)

                iris_ratio_x = (iris_x - outer_x) / eye_width if eye_width else 0.5
                iris_ratio_y = (iris_y - upper_y) / eye_height if eye_height else 0.5

                gaze_x_ok = 0.3 <= iris_ratio_x <= 0.7
                gaze_y_ok = 0.2 <= iris_ratio_y <= 0.8

                if gaze_x_ok and gaze_y_ok:
                    focused = True
                    lost_eye_counter = 0
                else:
                    lost_eye_counter += 1
                    if lost_eye_counter <= max_eye_loss_tolerance:
                        focused = True
                    else:
                        focused = False

                mp_drawing.draw_landmarks(
                    frame,
                    results.multi_face_landmarks[0],
                    mp_face_mesh.FACEMESH_TESSELATION,
                    drawing_spec,
                    drawing_spec,
                )
            else:
                # No face detected
                lost_eye_counter += 1
                if lost_eye_counter > max_eye_loss_tolerance:
                    focused = False

            current_time = time.time()

            # Focus vs distraction state machine
            if focused:
                if distraction_start is not None:
                    distraction_duration += current_time - distraction_start
                    distraction_start = None
                    alert_played_for_current_distraction = False
                if focus_start is None:
                    focus_start = current_time
            else:
                if focus_start is not None:
                    focus_duration += current_time - focus_start
                    focus_start = None
                if distraction_start is None:
                    distraction_start = current_time
                    alert_played_for_current_distraction = False
                else:
                    distracted_for = current_time - distraction_start
                    if (
                        distracted_for >= distraction_threshold
                        and not alert_played_for_current_distraction
                    ):
                        threading.Thread(target=play_alert, daemon=True).start()
                        alert_played_for_current_distraction = True

            if focused:
                status = "Focused"
                color = (0, 255, 0)
            elif distraction_start is not None and (
                current_time - distraction_start
            ) < distraction_threshold:
                status = "Temporarily unfocused"
                color = (0, 255, 255)
            else:
                status = "Distracted"
                color = (0, 0, 255)

            cv2.putText(
                frame,
                f"Status: {status}",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                color,
                2,
            )

            cv2.imshow("Attention Tracker", frame)

            if cv2.waitKey(5) & 0xFF == 27:
                break

    finally:
        cap.release()
        face_mesh.close()
        cv2.destroyAllWindows()

        if _alert_initialized:
            try:
                pygame.mixer.quit()
            except Exception:
                pass

        print("\n📊 Attention session summary:")
        print(f"✅ Focus time: {focus_duration:.2f} seconds")
        print(f"❗ Distraction time: {distraction_duration:.2f} seconds")


if __name__ == "__main__":
    run_attention_tracker()
