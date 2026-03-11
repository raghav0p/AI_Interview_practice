
import cv2
import numpy as np
from dataclasses import dataclass
from typing import Dict, Optional
import time
import threading

# Import both analysis models
from speaking_coach_model import SpeakingCoachModel, BodyLanguageMetrics
from audio_analysis_model import AudioAnalysisModel, VerbalMetrics


@dataclass
class ComprehensiveMetrics:
    """Container for complete analysis metrics"""
    # Body language metrics
    body_language: BodyLanguageMetrics
    
    # Verbal communication metrics
    verbal: VerbalMetrics
    
    # Combined overall score
    combined_overall_score: float
    
    # Performance grade
    grade: str
    
    # Timestamp
    timestamp: float


class IntegratedSpeakingCoach:
    """
    Integrated system combining body language and verbal analysis.
    
    This orchestrates both the visual (body language) and audio (verbal)
    analysis models to provide comprehensive public speaking feedback.
    """
    
    def __init__(self, 
                 video_buffer_size: int = 30,
                 audio_buffer_size: int = 10,
                 audio_chunk_duration: float = 3.0):
        """
        Initialize the integrated coaching system.
        
        Args:
            video_buffer_size: Frames for body language temporal analysis
            audio_buffer_size: Chunks for audio temporal analysis
            audio_chunk_duration: Duration of audio chunks (seconds)
        """
        print("Initializing Integrated AI Speaking Coach...")
        print("=" * 70)
        
        # Thread safety lock for MediaPipe
        self.processing_lock = threading.Lock()
        # Thread safety lock for Audio/Whisper
        self.audio_lock = threading.Lock()
        
        # Initialize body language model
        print("Loading body language analysis model...")
        self.body_language_model = SpeakingCoachModel(buffer_size=video_buffer_size)
        print("✓ Body language model ready")
        
        # Initialize audio analysis model
        print("Loading audio analysis model...")
        self.audio_model = AudioAnalysisModel(
            sample_rate=16000,
            chunk_duration=audio_chunk_duration,
            buffer_size=audio_buffer_size
        )
        print("✓ Audio analysis model ready")
        
        # Combined scoring weights
        # Body language and verbal get equal importance
        self.combined_weights = {
            'body_language': 0.50,
            'verbal': 0.50
        }
        
        # Performance tracking
        self.session_start = time.time()
        self.frame_count = 0
        self.metrics_history = []
        
        # Latest metrics
        self.latest_body_metrics: Optional[BodyLanguageMetrics] = None
        self.latest_verbal_metrics: Optional[VerbalMetrics] = None
        self.audio_enabled = True
        
        print("\n✓ System initialization complete!")
        print("=" * 70)
    
    
    def start_session(self, enable_audio: bool = True):
        """Initialize session state"""
        print("\nStarting coaching session...")
        self.audio_enabled = enable_audio
        self.session_start = time.time()
        self.metrics_history = []
        
        # Reset sub-models
        print("DEBUG: Acquiring processing_lock...")
        with self.processing_lock:
            print("DEBUG: Acquired processing_lock. Resetting body language model...")
            self.body_language_model.reset_session()
            print("DEBUG: Body language model reset complete.")
            
        print("DEBUG: Acquiring audio_lock...")
        with self.audio_lock:
            print("DEBUG: Acquired audio_lock. Resetting audio model...")
            self.audio_model.reset_session()
            print("DEBUG: Audio model reset complete.")
        
        if not self.audio_enabled:
            print("Audio analysis disabled for this session.")
            self.latest_verbal_metrics = self._create_audio_disabled_metrics()
        
        print("\n" + "=" * 70)
        print("SESSION ACTIVE - WAITING FOR STREAM")
        print("=" * 70)
    
    
    def process_external_frame(self, frame: np.ndarray) -> Optional[ComprehensiveMetrics]:
        """
        Process a video frame received from external source (frontend).
        
        Args:
            frame: BGR image array
            
        Returns:
            ComprehensiveMetrics if available
        """
        if frame is None:
            return None
            
        # Flip frame horizontally for mirror effect (optional, usually handled by frontend)
        # frame = cv2.flip(frame, 1)
        
        # Analyze body language with thread safety
        with self.processing_lock:
            annotated_frame, body_metrics = self.body_language_model.analyze_frame(frame)
            self.latest_body_metrics = body_metrics
            self.frame_count += 1
        
        # Check for audio updates (processed asynchronously)
        if self.audio_enabled:
             # Audio metrics are updated via process_external_audio
             pass
        
        # Create comprehensive metrics if both are available
        if self.latest_body_metrics and self.latest_verbal_metrics:
            comprehensive = self._create_comprehensive_metrics(
                self.latest_body_metrics,
                self.latest_verbal_metrics
            )
            self.metrics_history.append(comprehensive)
            return comprehensive
        
        # Return partial metrics if needed, or just body metrics wrapped
        if self.latest_body_metrics:
             # Create a temporary placeholder if verbal is missing but audio is enabled
             # This prevents the UI from waiting forever for the first audio chunk
             verbal = self.latest_verbal_metrics if self.latest_verbal_metrics else self._create_audio_disabled_metrics() # Placeholder
             
             return self._create_comprehensive_metrics(self.latest_body_metrics, verbal)

        return None

    def process_external_audio(self, audio_data: np.ndarray):
        """
        Process audio data received from external source.
        
        Args:
            audio_data: Float32 array of audio samples
        """
        if not self.audio_enabled:
            return

        # Pass to audio model with thread safety
        print("DEBUG: process_external_audio acquiring lock...")
        with self.audio_lock:
            print("DEBUG: process_external_audio acquired lock.")
            verbal_metrics = self.audio_model.process_external_audio_chunk(audio_data)
            
            if verbal_metrics:
                self.latest_verbal_metrics = verbal_metrics
        print("DEBUG: process_external_audio released lock.")

    
    def _create_comprehensive_metrics(self,
                                     body_metrics: BodyLanguageMetrics,
                                     verbal_metrics: VerbalMetrics) -> ComprehensiveMetrics:
        """
        Combine body language and verbal metrics into comprehensive score.
        
        Args:
            body_metrics: Body language analysis results
            verbal_metrics: Verbal communication analysis results
            
        Returns:
            ComprehensiveMetrics with combined scoring
        """
        # Calculate combined overall score
        combined_score = (
            body_metrics.overall_score * self.combined_weights['body_language'] +
            verbal_metrics.overall_score * self.combined_weights['verbal']
        )
        
        # Assign grade
        if combined_score >= 9.0:
            grade = "A+ (Exceptional)"
        elif combined_score >= 8.5:
            grade = "A (Excellent)"
        elif combined_score >= 8.0:
            grade = "A- (Very Good)"
        elif combined_score >= 7.5:
            grade = "B+ (Good)"
        elif combined_score >= 7.0:
            grade = "B (Above Average)"
        elif combined_score >= 6.5:
            grade = "B- (Satisfactory)"
        elif combined_score >= 6.0:
            grade = "C+ (Fair)"
        elif combined_score >= 5.0:
            grade = "C (Adequate)"
        else:
            grade = "D (Needs Improvement)"
        
        return ComprehensiveMetrics(
            body_language=body_metrics,
            verbal=verbal_metrics,
            combined_overall_score=combined_score,
            grade=grade,
            timestamp=time.time()
        )
    
    def get_current_metrics(self) -> Optional[ComprehensiveMetrics]:
        """
        Get the latest comprehensive metrics.
        
        Returns:
            ComprehensiveMetrics if both body and verbal metrics are available, None otherwise
        """
        if self.latest_body_metrics and self.latest_verbal_metrics:
            return self._create_comprehensive_metrics(
                self.latest_body_metrics,
                self.latest_verbal_metrics
            )
        if self.latest_body_metrics and not self.audio_enabled:
            return self._create_comprehensive_metrics(
                self.latest_body_metrics,
                self._create_audio_disabled_metrics()
            )
        return None
    
    
    def get_comprehensive_report(self) -> str:
        """
        Generate detailed comprehensive report.
        
        Returns:
            Formatted report string
        """
        if not self.latest_body_metrics or not self.latest_verbal_metrics:
            return "Insufficient data for comprehensive report"
        
        comprehensive = self._create_comprehensive_metrics(
            self.latest_body_metrics,
            self.latest_verbal_metrics
        )
        
        elapsed = time.time() - self.session_start
        elapsed_min = int(elapsed // 60)
        elapsed_sec = int(elapsed % 60)
        
        report = f"""
╔════════════════════════════════════════════════════════════════════════╗
║          AI PUBLIC SPEAKING COACH - COMPREHENSIVE REPORT               ║
╠════════════════════════════════════════════════════════════════════════╣
║                                                                        ║
║  OVERALL PERFORMANCE                                                   ║
║  ════════════════════                                                  ║
║  Combined Score: {comprehensive.combined_overall_score:.1f}/10                                               ║
║  Grade: {comprehensive.grade:<30}                           ║
║  Session Duration: {elapsed_min:02d}:{elapsed_sec:02d}                                              ║
║                                                                        ║
╠════════════════════════════════════════════════════════════════════════╣
║                                                                        ║
║  BODY LANGUAGE ANALYSIS (50%)                                          ║
║  ════════════════════════════                                          ║
║  Overall Body Language Score: {comprehensive.body_language.overall_score:.1f}/10                            ║
║                                                                        ║
║  • Eye Contact: {comprehensive.body_language.eye_contact_score:.1f}/10                                      ║
║    {comprehensive.body_language.feedback['eye_contact']:<66} ║
║                                                                        ║
║  • Facial Expression: {comprehensive.body_language.facial_expression_score:.1f}/10                          ║
║    {comprehensive.body_language.feedback['facial_expression']:<66} ║
║                                                                        ║
║  • Hand Movement: {comprehensive.body_language.hand_movement_score:.1f}/10                                  ║
║    {comprehensive.body_language.feedback['hand_movement']:<66} ║
║                                                                        ║
║  • Posture: {comprehensive.body_language.posture_score:.1f}/10                                              ║
║    {comprehensive.body_language.feedback['posture']:<66} ║
║                                                                        ║
╠════════════════════════════════════════════════════════════════════════╣
║                                                                        ║
║  VERBAL COMMUNICATION ANALYSIS (50%)                                   ║
║  ═══════════════════════════════════                                   ║
║  Overall Verbal Score: {comprehensive.verbal.overall_score:.1f}/10                                          ║
║                                                                        ║
║  • Tone: {comprehensive.verbal.tone_score:.1f}/10                                                           ║
║    {comprehensive.verbal.feedback['tone']:<66} ║
║                                                                        ║
║  • Pitch: {comprehensive.verbal.pitch_score:.1f}/10                                                         ║
║    {comprehensive.verbal.feedback['pitch']:<66} ║
║    Average Pitch: {comprehensive.verbal.avg_pitch:.1f} Hz | Variance: {comprehensive.verbal.pitch_variance:.1f}                  ║
║                                                                        ║
║  • Pace: {comprehensive.verbal.pace_score:.1f}/10                                                           ║
║    {comprehensive.verbal.feedback['pace']:<66} ║
║    Speaking Rate: {comprehensive.verbal.speech_rate:.1f} words/minute                              ║
║                                                                        ║
║  • Filler Words: {comprehensive.verbal.filler_words_score:.1f}/10                                           ║
║    {comprehensive.verbal.feedback['filler_words']:<66} ║
║    Total Fillers: {self.audio_model.total_fillers:<10} | Total Words: {self.audio_model.total_words:<10}               ║
║                                                                        ║
╠════════════════════════════════════════════════════════════════════════╣
║                                                                        ║
║  KEY RECOMMENDATIONS                                                   ║
║  ══════════════════                                                    ║
{self._generate_recommendations(comprehensive)}
║                                                                        ║
╚════════════════════════════════════════════════════════════════════════╝
"""
        return report
    
    
    def _generate_recommendations(self, metrics: ComprehensiveMetrics) -> str:
        """Generate personalized recommendations based on scores"""
        recommendations = []
        
        # Analyze weakest areas
        scores = {
            'Eye Contact': metrics.body_language.eye_contact_score,
            'Facial Expression': metrics.body_language.facial_expression_score,
            'Hand Movement': metrics.body_language.hand_movement_score,
            'Posture': metrics.body_language.posture_score,
            'Tone': metrics.verbal.tone_score,
            'Pitch': metrics.verbal.pitch_score,
            'Pace': metrics.verbal.pace_score,
            'Filler Words': metrics.verbal.filler_words_score
        }
        
        # Find areas needing improvement (score < 7)
        weak_areas = [(k, v) for k, v in scores.items() if v < 7.0]
        weak_areas.sort(key=lambda x: x[1])  # Sort by score
        
        if not weak_areas:
            recommendations.append("║  • Excellent performance across all parameters!                       ║")
            recommendations.append("║  • Continue practicing to maintain this high level.                   ║")
        else:
            recommendations.append("║  Focus on these areas for improvement:                                ║")
            recommendations.append("║                                                                        ║")
            
            for i, (area, score) in enumerate(weak_areas[:3], 1):  # Top 3 weakest
                recommendations.append(f"║  {i}. {area:<25} (Score: {score:.1f}/10)                          ║")
        
        return '\\n'.join(recommendations)
    
    
    def save_report(self, filename: Optional[str] = None):
        """Save comprehensive report to file"""
        if filename is None:
            timestamp = time.strftime("%Y%m%d_%H%M%S")
            filename = f"speaking_coach_report_{timestamp}.txt"
        
        report = self.get_comprehensive_report()
        
        with open(filename, 'w') as f:
            f.write(report)
        
        print(f"\\n✓ Report saved to: {filename}")
    
    
    def cleanup(self):
        """Clean up resources"""
        print("\nCleaning up resources...")
        
        # Cleanup models with error handling
        try:
            self.audio_model.cleanup()
        except Exception as e:
            print(f"Warning: Error cleaning up audio model: {e}")
            
        try:
            self.body_language_model.cleanup()
        except Exception as e:
            print(f"Warning: Error cleaning up body language model: {e}")
        
        print("✓ Cleanup complete.")

    def _create_audio_disabled_metrics(self) -> VerbalMetrics:
        """Return placeholder metrics when audio analysis is disabled."""
        return VerbalMetrics(
            tone_score=0.0,
            pitch_score=0.0,
            filler_words_score=0.0,
            pace_score=0.0,
            overall_score=0.0,
            feedback={
                'tone': 'Audio analysis disabled for this session.',
                'pitch': 'Audio analysis disabled for this session.',
                'pace': 'Audio analysis disabled for this session.',
                'filler_words': 'Audio analysis disabled for this session.'
            },
            detected_fillers=[],
            speech_rate=0.0,
            avg_pitch=0.0,
            pitch_variance=0.0
        )