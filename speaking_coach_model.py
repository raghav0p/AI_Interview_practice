
import cv2
import mediapipe as mp
import numpy as np
from collections import deque
from scipy.spatial import distance
from dataclasses import dataclass
from typing import Dict, Tuple, List
import time


@dataclass
class BodyLanguageMetrics:
    """Container for body language analysis metrics"""
    eye_contact_score: float
    facial_expression_score: float
    hand_movement_score: float
    posture_score: float
    overall_score: float
    feedback: Dict[str, str]


class SpeakingCoachModel:
    """
    Main model class for analyzing body language in real-time.
    
    This system uses MediaPipe for pose, face, and hand landmark detection,
    then applies custom algorithms to score various body language parameters.
    """
    
    def __init__(self, buffer_size: int = 30):
        """
        Initialize the speaking coach model.
        
        Args:
            buffer_size: Number of frames to maintain for temporal analysis
        """
        # Initialize MediaPipe solutions
        self.mp_pose = mp.solutions.pose
        self.mp_face_mesh = mp.solutions.face_mesh
        self.mp_hands = mp.solutions.hands
        self.mp_drawing = mp.solutions.drawing_utils
        
        # Initialize detectors with optimized settings
        self.pose = self.mp_pose.Pose(
            static_image_mode=False,
            model_complexity=1,
            smooth_landmarks=True,
            min_detection_confidence=0.7,
            min_tracking_confidence=0.7
        )
        
        self.face_mesh = self.mp_face_mesh.FaceMesh(
            static_image_mode=False,
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=0.7,
            min_tracking_confidence=0.7
        )
        
        self.hands = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=2,
            min_detection_confidence=0.7,
            min_tracking_confidence=0.7
        )
        
        # Temporal buffers for smoothing and tracking
        self.eye_gaze_buffer = deque(maxlen=buffer_size)
        self.head_pose_buffer = deque(maxlen=buffer_size)
        self.hand_position_buffer = deque(maxlen=buffer_size)
        self.shoulder_angle_buffer = deque(maxlen=buffer_size)
        self.facial_expression_buffer = deque(maxlen=buffer_size)
        
        # Scoring weights
        self.weights = {
            'eye_contact': 0.30,
            'facial_expression': 0.25,
            'hand_movement': 0.20,
            'posture': 0.25
        }
        
        # Performance tracking
        self.frame_count = 0
        self.start_time = time.time()
        
    def reset_session(self):
        """Reset all temporal buffers and counters for a new session"""
        self.eye_gaze_buffer.clear()
        self.head_pose_buffer.clear()
        self.hand_position_buffer.clear()
        self.shoulder_angle_buffer.clear()
        self.facial_expression_buffer.clear()
        
        self.frame_count = 0
        self.start_time = time.time()
        print("SpeakingCoachModel session reset.")
        
    
    def analyze_frame(self, frame: np.ndarray) -> Tuple[np.ndarray, BodyLanguageMetrics]:
        """
        Analyze a single frame and return annotated frame with metrics.
        
        Args:
            frame: Input BGR image from webcam (numpy array)
            
        Returns:
            Tuple of (annotated_frame, metrics)
        """
        self.frame_count += 1
        h, w, _ = frame.shape
        
        # Convert BGR to RGB for MediaPipe
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        # Run all detections
        pose_results = self.pose.process(rgb_frame)
        face_results = self.face_mesh.process(rgb_frame)
        hand_results = self.hands.process(rgb_frame)
        
        # Check for face presence first (Anti-Ghosting)
        if not face_results.multi_face_landmarks:
            # If no face, we assume no user is present.
            # Return neutral/empty metrics to avoid "ghost" readings.
            return self._create_empty_metrics(frame)

        # Analyze each parameter
        eye_score, eye_feedback = self._analyze_eye_contact(face_results, h, w)
        face_score, face_feedback = self._analyze_facial_expression(face_results)
        hand_score, hand_feedback = self._analyze_hand_movement(hand_results, h, w)
        posture_score, posture_feedback = self._analyze_posture(pose_results, h, w)
        
        # Calculate overall score
        overall_score = (
            eye_score * self.weights['eye_contact'] +
            face_score * self.weights['facial_expression'] +
            hand_score * self.weights['hand_movement'] +
            posture_score * self.weights['posture']
        )
        
        # Create metrics object
        metrics = BodyLanguageMetrics(
            eye_contact_score=eye_score,
            facial_expression_score=face_score,
            hand_movement_score=hand_score,
            posture_score=posture_score,
            overall_score=overall_score,
            feedback={
                'eye_contact': eye_feedback,
                'facial_expression': face_feedback,
                'hand_movement': hand_feedback,
                'posture': posture_feedback
            }
        )
        
        # Draw annotations
        annotated_frame = self._draw_annotations(
            frame.copy(), pose_results, face_results, hand_results, metrics
        )
        
        return annotated_frame, metrics
    
    def _create_empty_metrics(self, frame: np.ndarray) -> Tuple[np.ndarray, BodyLanguageMetrics]:
        """Return neutral metrics when no user is detected"""
        metrics = BodyLanguageMetrics(
            eye_contact_score=0.0,
            facial_expression_score=0.0,
            hand_movement_score=0.0,
            posture_score=0.0,
            overall_score=0.0,
            feedback={
                'eye_contact': "No face detected",
                'facial_expression': "No face detected",
                'hand_movement': "No user detected",
                'posture': "No user detected"
            }
        )
        return frame, metrics
    
    
    def _analyze_eye_contact(self, face_results, h: int, w: int) -> Tuple[float, str]:
        """
        Analyze eye contact quality using iris tracking and head pose.
        """
        if not face_results or not face_results.multi_face_landmarks:
            return 0.0, "No face detected"
        
        landmarks = face_results.multi_face_landmarks[0].landmark
        
        # --- 1. Head Pose Estimation ---
        # Nose tip (1), Chin (152), Left Eye Outer (33), Right Eye Outer (263), Left Mouth (61), Right Mouth (291)
        # We'll use a simplified geometric approach for yaw/pitch
        nose_tip = np.array([landmarks[1].x, landmarks[1].y])
        left_eye = np.array([landmarks[33].x, landmarks[33].y])
        right_eye = np.array([landmarks[263].x, landmarks[263].y])
        
        # Yaw: Ratio of nose position between eyes
        eye_dist = np.linalg.norm(right_eye - left_eye)
        nose_to_left = np.linalg.norm(nose_tip - left_eye)
        yaw_ratio = nose_to_left / (eye_dist + 1e-6) # ~0.5 is center
        
        # Pitch: Nose position relative to eye center height
        eye_center_y = (left_eye[1] + right_eye[1]) / 2
        pitch_diff = nose_tip[1] - eye_center_y # Positive = looking down (usually)
        
        # Head Pose Check (0.3 to 0.7 is roughly +/- 20-30 degrees yaw)
        is_head_facing_forward = 0.3 < yaw_ratio < 0.7
        
        # --- 2. Blink Detection (EAR - Eye Aspect Ratio) ---
        # Left Eye: 33, 160, 158, 133, 153, 144
        def get_ear(eye_indices):
            # Vertical distances
            v1 = np.linalg.norm(np.array([landmarks[eye_indices[1]].x, landmarks[eye_indices[1]].y]) - 
                                np.array([landmarks[eye_indices[5]].x, landmarks[eye_indices[5]].y]))
            v2 = np.linalg.norm(np.array([landmarks[eye_indices[2]].x, landmarks[eye_indices[2]].y]) - 
                                np.array([landmarks[eye_indices[4]].x, landmarks[eye_indices[4]].y]))
            # Horizontal distance
            h_dist = np.linalg.norm(np.array([landmarks[eye_indices[0]].x, landmarks[eye_indices[0]].y]) - 
                               np.array([landmarks[eye_indices[3]].x, landmarks[eye_indices[3]].y]))
            return (v1 + v2) / (2.0 * h_dist + 1e-6)

        left_indices = [33, 160, 158, 133, 153, 144]
        right_indices = [362, 385, 387, 263, 373, 380]
        
        ear = (get_ear(left_indices) + get_ear(right_indices)) / 2.0
        is_blinking = ear < 0.15 # Threshold for blinking
        
        if is_blinking:
            # If blinking, carry over previous state (don't penalize)
            if len(self.eye_gaze_buffer) > 0:
                self.eye_gaze_buffer.append(self.eye_gaze_buffer[-1])
            else:
                self.eye_gaze_buffer.append(1.0)
            return 8.0, "Blinking (Natural)"

        # --- 3. Iris Tracking ---
        # Left eye: inner=133, outer=33, iris=468
        # Right eye: inner=362, outer=263, iris=473
        left_eye_inner = np.array([landmarks[133].x, landmarks[133].y])
        left_eye_outer = np.array([landmarks[33].x, landmarks[33].y])
        left_iris = np.array([landmarks[468].x, landmarks[468].y])
        
        right_eye_inner = np.array([landmarks[362].x, landmarks[362].y])
        right_eye_outer = np.array([landmarks[263].x, landmarks[263].y])
        right_iris = np.array([landmarks[473].x, landmarks[473].y])
        
        # Calculate iris position ratio
        left_ratio = (left_iris[0] - left_eye_inner[0]) / (left_eye_outer[0] - left_eye_inner[0] + 1e-6)
        right_ratio = (right_iris[0] - right_eye_inner[0]) / (right_eye_outer[0] - right_eye_inner[0] + 1e-6)
        
        avg_ratio = (left_ratio + right_ratio) / 2.0
        
        # Widen thresholds: 0.3 to 0.7 is acceptable
        is_iris_centered = 0.3 <= avg_ratio <= 0.7
        
        # Combine Head Pose and Iris
        is_looking_at_camera = is_head_facing_forward and is_iris_centered
        
        # Add to temporal buffer
        self.eye_gaze_buffer.append(1.0 if is_looking_at_camera else 0.0)
        
        # Calculate score
        if len(self.eye_gaze_buffer) > 10:
            forward_gaze_ratio = np.mean(self.eye_gaze_buffer)
            
            if forward_gaze_ratio >= 0.7:
                score = 10.0
                feedback = "Excellent eye contact!"
            elif forward_gaze_ratio >= 0.5:
                score = 8.0
                feedback = "Good eye contact."
            elif forward_gaze_ratio >= 0.3:
                score = 6.0
                feedback = "Look at the camera more often."
            else:
                score = 4.0
                feedback = "Poor eye contact. Face the camera."
        else:
            score = 5.0
            feedback = "Analyzing..."
        
        return score, feedback
    
    
    def _analyze_facial_expression(self, face_results) -> Tuple[float, str]:
        """
        Analyze facial expressions using normalized metrics.
        """
        if not face_results or not face_results.multi_face_landmarks:
            return 0.0, "No face detected"
        
        landmarks = face_results.multi_face_landmarks[0].landmark
        
        # Face Width Reference (Cheek to Cheek)
        # Left Cheek: 234, Right Cheek: 454
        left_cheek = np.array([landmarks[234].x, landmarks[234].y])
        right_cheek = np.array([landmarks[454].x, landmarks[454].y])
        face_width = np.linalg.norm(left_cheek - right_cheek) + 1e-6
        
        # Mouth landmarks
        upper_lip = landmarks[13].y
        lower_lip = landmarks[14].y
        left_mouth = landmarks[61]
        right_mouth = landmarks[291]
        
        # 1. Normalized Mouth Opening
        mouth_opening = abs(lower_lip - upper_lip)
        norm_mouth_opening = mouth_opening / face_width
        
        # 2. Normalized Smile Width
        smile_width = distance.euclidean(
            [left_mouth.x, left_mouth.y],
            [right_mouth.x, right_mouth.y]
        )
        norm_smile_width = smile_width / face_width
        
        # 3. Eyebrow Position (Engagement)
        left_brow = landmarks[70].y
        right_brow = landmarks[300].y
        nose_bridge = landmarks[6].y
        
        brow_height = nose_bridge - (left_brow + right_brow) / 2.0
        norm_brow_height = brow_height / face_width
        
        # Create expression vector for variance
        expression_vector = np.array([norm_mouth_opening, norm_smile_width, norm_brow_height])
        self.facial_expression_buffer.append(expression_vector)
        
        if len(self.facial_expression_buffer) > 15:
            # Calculate variance (naturalness indicator)
            expression_array = np.array(self.facial_expression_buffer)
            variance = np.mean(np.std(expression_array, axis=0))
            
            # Scoring Logic (Calibrated for normalized values)
            # Typical norm_smile_width: Neutral ~0.35, Smile > 0.40
            # Typical variance: Static < 0.002, Dynamic > 0.005
            
            smile_score = 0.0
            if norm_smile_width > 0.42:
                smile_score = 10.0
            elif norm_smile_width > 0.38:
                smile_score = 7.0
            else:
                smile_score = 5.0
                
            # Variance score (Dynamic face = good)
            variance_score = min(variance * 2000, 10.0) # Scale 0.005 -> 10.0
            
            combined_score = (smile_score * 0.5 + variance_score * 0.5)
            
            if combined_score >= 7.5:
                feedback = "Excellent! Natural and engaging expressions."
            elif combined_score >= 5.5:
                feedback = "Good expressions. Try to be slightly more animated."
            elif combined_score >= 3.5:
                feedback = "Facial expression seems tense. Relax and smile naturally."
            else:
                feedback = "Limited facial engagement. Show more expression."
            
            score = combined_score
        else:
            score = 5.0
            feedback = "Analyzing facial expressions..."
        
        return score, feedback
    
    
    def _analyze_hand_movement(self, hand_results, h: int, w: int) -> Tuple[float, str]:
        """
        Analyze hand movements for appropriate gesturing.
        
        Algorithm:
        1. Detect hand presence and position
        2. Track hand velocity and movement patterns
        3. Score based on gesture frequency and smoothness
        4. Penalize excessive fidgeting or frozen hands
        
        Returns:
            Tuple of (score 0-10, feedback string)
        """
        if not hand_results or not hand_results.multi_hand_landmarks:
            # No hands detected - could be good (hands at side) or bad (hidden)
            self.hand_position_buffer.append(None)
            
            if len(self.hand_position_buffer) > 20:
                none_ratio = sum(1 for x in self.hand_position_buffer if x is None) / len(self.hand_position_buffer)
                
                if none_ratio > 0.8:
                    return 6.0, "Hands not visible. Use purposeful gestures occasionally."
                else:
                    return 7.0, "Good balance of gestures and stillness."
            
            return 5.0, "Analyzing hand movements..."
        
        # Calculate hand positions
        hand_positions = []
        for hand_landmarks in hand_results.multi_hand_landmarks:
            # Use wrist position as reference
            wrist = hand_landmarks.landmark[0]
            hand_positions.append([wrist.x, wrist.y])
        
        # Add to buffer
        self.hand_position_buffer.append(hand_positions)
        
        if len(self.hand_position_buffer) > 20:
            # Calculate movement metrics
            positions = [p for p in self.hand_position_buffer if p is not None]
            
            if len(positions) < 10:
                return 6.0, "Hands occasionally visible. Use more purposeful gestures."
            
            # Calculate velocity (frame-to-frame movement)
            velocities = []
            for i in range(1, len(positions)):
                if len(positions[i]) > 0 and len(positions[i-1]) > 0:
                    dist = distance.euclidean(positions[i][0][:2], positions[i-1][0][:2])
                    velocities.append(dist)
            
            if len(velocities) > 0:
                avg_velocity = np.mean(velocities)
                velocity_variance = np.std(velocities)
                
                # Optimal: moderate movement with some variance
                # Too fast = fidgeting, Too slow = frozen
                
                if 0.005 < avg_velocity < 0.025 and velocity_variance > 0.002:
                    score = 9.0
                    feedback = "Excellent! Natural and purposeful hand gestures."
                elif 0.002 < avg_velocity < 0.04:
                    score = 7.0
                    feedback = "Good hand movements. Keep gestures natural."
                elif avg_velocity > 0.05:
                    score = 4.0
                    feedback = "Excessive hand movement detected. Slow down gestures."
                else:
                    score = 5.5
                    feedback = "Hands seem static. Use more purposeful gestures."
            else:
                score = 6.0
                feedback = "Analyzing hand gesture patterns..."
        else:
            score = 5.0
            feedback = "Analyzing hand movements..."
        
        return score, feedback
    
    
    def _analyze_posture(self, pose_results, h: int, w: int) -> Tuple[float, str]:
        """
        Analyze upper body posture (shoulders, spine alignment).
        
        Algorithm:
        1. Calculate shoulder alignment (horizontal level)
        2. Measure spine angle (leaning detection)
        3. Track head position relative to shoulders
        4. Score based on upright, confident posture
        
        Returns:
            Tuple of (score 0-10, feedback string)
        """
        if not pose_results or not pose_results.pose_landmarks:
            return 5.0, "No pose detected"
        
        landmarks = pose_results.pose_landmarks.landmark
        
        # Key landmarks: nose=0, left_shoulder=11, right_shoulder=12
        nose = landmarks[0]
        left_shoulder = landmarks[11]
        right_shoulder = landmarks[12]
        
        # Calculate shoulder angle (should be horizontal)
        shoulder_angle = np.degrees(np.arctan2(
            right_shoulder.y - left_shoulder.y,
            right_shoulder.x - left_shoulder.x
        ))
        
        # Calculate head-shoulder alignment (vertical)
        shoulder_center_x = (left_shoulder.x + right_shoulder.x) / 2.0
        shoulder_center_y = (left_shoulder.y + right_shoulder.y) / 2.0
        
        head_offset = abs(nose.x - shoulder_center_x)
        spine_lean = abs(shoulder_angle)
        
        # Add to buffer
        self.shoulder_angle_buffer.append(shoulder_angle)
        
        if len(self.shoulder_angle_buffer) > 15:
            avg_angle = np.mean(self.shoulder_angle_buffer)
            angle_stability = np.std(self.shoulder_angle_buffer)
            
            # Scoring logic
            # Good posture: shoulders level (angle near 0), head centered, stable
            
            posture_score = 10.0
            
            # Penalize shoulder tilt
            if abs(avg_angle) > 15:
                posture_score -= 3.0
            elif abs(avg_angle) > 8:
                posture_score -= 1.5
            
            # Penalize head offset
            if head_offset > 0.15:
                posture_score -= 3.0
            elif head_offset > 0.08:
                posture_score -= 1.5
            
            # Penalize instability
            if angle_stability > 10:
                posture_score -= 2.0
            
            posture_score = max(0.0, posture_score)
            
            # Generate feedback
            if posture_score >= 8.5:
                feedback = "Excellent posture! Upright and confident."
            elif posture_score >= 6.5:
                feedback = "Good posture. Keep shoulders level and head centered."
            elif posture_score >= 4.0:
                feedback = "Posture needs improvement. Straighten your back."
            else:
                feedback = "Poor posture detected. Stand/sit upright with shoulders back."
            
            score = posture_score
        else:
            score = 5.0
            feedback = "Analyzing posture..."
        
        return score, feedback
    
    
    def _draw_annotations(self, frame: np.ndarray, pose_results, face_results, 
                         hand_results, metrics: BodyLanguageMetrics) -> np.ndarray:
        """
        Draw landmarks and score overlays on the frame.
        
        Args:
            frame: Original frame
            pose_results: MediaPipe pose results
            face_results: MediaPipe face results
            hand_results: MediaPipe hand results
            metrics: Calculated metrics
            
        Returns:
            Annotated frame
        """
        h, w, _ = frame.shape
        
        # Draw pose landmarks
        if pose_results and pose_results.pose_landmarks:
            self.mp_drawing.draw_landmarks(
                frame,
                pose_results.pose_landmarks,
                self.mp_pose.POSE_CONNECTIONS,
                self.mp_drawing.DrawingSpec(color=(0, 255, 0), thickness=2),
                self.mp_drawing.DrawingSpec(color=(0, 0, 255), thickness=2)
            )
        
        # Draw hand landmarks
        if hand_results and hand_results.multi_hand_landmarks:
            for hand_landmarks in hand_results.multi_hand_landmarks:
                self.mp_drawing.draw_landmarks(
                    frame,
                    hand_landmarks,
                    self.mp_hands.HAND_CONNECTIONS,
                    self.mp_drawing.DrawingSpec(color=(255, 255, 0), thickness=2),
                    self.mp_drawing.DrawingSpec(color=(255, 0, 255), thickness=2)
                )
        
        # Draw score overlay
        overlay = frame.copy()
        
        # Semi-transparent background for scores
        cv2.rectangle(overlay, (10, 10), (400, 250), (0, 0, 0), -1)
        frame = cv2.addWeighted(overlay, 0.6, frame, 0.4, 0)
        
        # Display scores
        y_offset = 40
        cv2.putText(frame, f"Overall Score: {metrics.overall_score:.1f}/10", 
                   (20, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        
        y_offset += 35
        cv2.putText(frame, f"Eye Contact: {metrics.eye_contact_score:.1f}", 
                   (20, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        y_offset += 30
        cv2.putText(frame, f"Facial Expr: {metrics.facial_expression_score:.1f}", 
                   (20, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        y_offset += 30
        cv2.putText(frame, f"Hand Movement: {metrics.hand_movement_score:.1f}", 
                   (20, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        y_offset += 30
        cv2.putText(frame, f"Posture: {metrics.posture_score:.1f}", 
                   (20, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        # Display FPS
        elapsed = time.time() - self.start_time
        fps = self.frame_count / elapsed if elapsed > 0 else 0
        cv2.putText(frame, f"FPS: {fps:.1f}", (w - 150, 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        
        return frame
    
    
    def get_detailed_feedback(self, metrics: BodyLanguageMetrics) -> str:
        """
        Generate comprehensive feedback report.
        
        Args:
            metrics: Body language metrics
            
        Returns:
            Formatted feedback string
        """
        report = f"""
╔════════════════════════════════════════════════════════════════╗
║         AI PUBLIC SPEAKING COACH - PERFORMANCE REPORT          ║
╠════════════════════════════════════════════════════════════════╣
║ Overall Score: {metrics.overall_score:.1f}/10                                        ║
╠════════════════════════════════════════════════════════════════╣
║ EYE CONTACT ({metrics.eye_contact_score:.1f}/10)                                      ║
║ {metrics.feedback['eye_contact']:<60} ║
║                                                                ║
║ FACIAL EXPRESSION ({metrics.facial_expression_score:.1f}/10)                          ║
║ {metrics.feedback['facial_expression']:<60} ║
║                                                                ║
║ HAND MOVEMENT ({metrics.hand_movement_score:.1f}/10)                                  ║
║ {metrics.feedback['hand_movement']:<60} ║
║                                                                ║
║ POSTURE ({metrics.posture_score:.1f}/10)                                              ║
║ {metrics.feedback['posture']:<60} ║
╚════════════════════════════════════════════════════════════════╝
"""
        return report
    
    
    def cleanup(self):
        """Release resources - MUST NOT CRASH"""
        # MediaPipe can throw ValueError: _graph is None when closing
        # We need to catch ALL exceptions to prevent server crashes
        
        if hasattr(self, 'pose') and self.pose is not None:
            try:
                self.pose.close()
                self.pose = None
            except:
                pass  # Silently ignore all errors
                
        if hasattr(self, 'face_mesh') and self.face_mesh is not None:
            try:
                self.face_mesh.close()
                self.face_mesh = None
            except:
                pass  # Silently ignore all errors
                
        if hasattr(self, 'hands') and self.hands is not None:
            try:
                self.hands.close()
                self.hands = None
            except:
                pass  # Silently ignore all errors

def main():
    """
    Main execution function for real-time analysis.
    Captures webcam feed and processes each frame.
    """
    print("Initializing AI Public Speaking Coach...")
    
    # Initialize model
    model = SpeakingCoachModel(buffer_size=30)
    
    # Initialize webcam
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    
    if not cap.isOpened():
        print("Error: Could not open webcam")
        return
    
    print("System ready! Press 'q' to quit, 'r' for detailed report")
    
    latest_metrics = None
    
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("Error: Failed to capture frame")
                break
            
            # Flip frame horizontally for mirror effect
            frame = cv2.flip(frame, 1)
            
            # Analyze frame
            annotated_frame, metrics = model.analyze_frame(frame)
            latest_metrics = metrics
            
            # Display
            cv2.imshow('AI Public Speaking Coach', annotated_frame)
            
            # Handle keyboard input
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('r') and latest_metrics:
                print(model.get_detailed_feedback(latest_metrics))
    
    finally:
        # Cleanup
        cap.release()
        cv2.destroyAllWindows()
        model.cleanup()
        
        # Final report
        if latest_metrics:
            print("\n" + "="*70)
            print("FINAL SESSION REPORT")
            print("="*70)
            print(model.get_detailed_feedback(latest_metrics))


if __name__ == "__main__":
    main()