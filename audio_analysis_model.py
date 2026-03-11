import numpy as np
import librosa
import wave
from collections import deque
from dataclasses import dataclass
from typing import Dict, Tuple, List, Optional
import time
import threading
import queue
import re
from scipy import signal
from scipy.stats import zscore

try:
    import parselmouth
    from parselmouth.praat import call
    PARSELMOUTH_AVAILABLE = True
except ImportError:
    PARSELMOUTH_AVAILABLE = False
    print("Warning: parselmouth not available. Pitch analysis will be limited.")

try:
    import whisper
    WHISPER_AVAILABLE = True
except ImportError:
    WHISPER_AVAILABLE = False
    print("Warning: whisper not available. Using basic transcription.")


@dataclass
class VerbalMetrics:
    """Container for verbal communication analysis metrics"""
    tone_score: float
    pitch_score: float
    filler_words_score: float
    pace_score: float
    overall_score: float
    feedback: Dict[str, str]
    detected_fillers: List[str]
    speech_rate: float  # words per minute
    avg_pitch: float  # Hz
    pitch_variance: float


class AudioAnalysisModel:
    """
    Main model class for analyzing verbal communication in real-time.
    """
    
    # Filler words to detect (can be expanded)
    FILLER_WORDS = {
        'um', 'uh', 'er', 'ah', 'like', 'you know', 'so', 'basically',
        'actually', 'literally', 'right', 'okay', 'well', 'hmm', 'mhm',
        'kind of', 'sort of', 'i mean', 'you see'
    }
    
    # Optimal ranges based on public speaking research
    OPTIMAL_PITCH_RANGE = (85, 255)  # Hz (male: 85-180, female: 165-255)
    OPTIMAL_PACE_RANGE = (140, 160)  # words per minute
    MAX_FILLER_RATE = 2.0  # fillers per minute
    
    def __init__(self, 
                 sample_rate: int = 16000,
                 chunk_duration: float = 5.0,
                 buffer_size: int = 10):
        """
        Initialize the audio analysis model.
        
        Args:
            sample_rate: Audio sampling rate (Hz)
            chunk_duration: Duration of audio chunks for analysis (seconds)
            buffer_size: Number of chunks to maintain for temporal analysis
        """
        self.sample_rate = sample_rate
        self.chunk_duration = chunk_duration
        self.chunk_samples = int(sample_rate * chunk_duration)
        
        # Audio buffer for processing
        self.audio_buffer = np.array([], dtype=np.float32)
        
        # Temporal buffers for smoothing
        self.pitch_buffer = deque(maxlen=buffer_size)
        self.pace_buffer = deque(maxlen=buffer_size)
        self.tone_buffer = deque(maxlen=buffer_size)
        self.filler_buffer = deque(maxlen=buffer_size)
        
        # Transcription history
        self.transcription_history = []
        self.total_words = 0
        self.total_fillers = 0
        
        # Performance tracking
        self.analysis_count = 0
        self.start_time = time.time()
        
        # Scoring weights
        self.weights = {
            'tone': 0.25,
            'pitch': 0.25,
            'filler_words': 0.25,
            'pace': 0.25
        }
        
        # Initialize Whisper model (lightweight version for real-time)
        if WHISPER_AVAILABLE:
            print("Loading Whisper model (tiny)...")
            self.whisper_model = whisper.load_model("tiny")
            print("Whisper model loaded successfully")
        else:
            self.whisper_model = None
    
    
    def reset_session(self):
        """Reset all counters and buffers for a new session"""
        self.audio_buffer = np.array([], dtype=np.float32)
        self.pitch_buffer.clear()
        self.pace_buffer.clear()
        self.tone_buffer.clear()
        self.filler_buffer.clear()
        
        self.transcription_history = []
        self.total_words = 0
        self.total_fillers = 0
        self.analysis_count = 0
        self.start_time = time.time()
        print("AudioAnalysisModel session reset.")

    def process_external_audio_chunk(self, audio_data: np.ndarray) -> Optional[VerbalMetrics]:
        """
        Process externally provided audio data.
        
        Args:
            audio_data: Float32 array of audio samples
            
        Returns:
            VerbalMetrics if enough audio accumulated, None otherwise
        """
        # Append to buffer
        self.audio_buffer = np.concatenate([self.audio_buffer, audio_data])
        
        # Check if we have enough audio
        if len(self.audio_buffer) < self.chunk_samples:
            return None
        
        # Extract chunk for processing
        audio_chunk = self.audio_buffer[:self.chunk_samples]
        self.audio_buffer = self.audio_buffer[self.chunk_samples:]
        
        self.analysis_count += 1
        
        # Transcribe ONCE for this chunk
        transcription = self._transcribe_audio(audio_chunk)
        
        # Analyze all parameters
        tone_score, tone_feedback = self._analyze_tone(audio_chunk)
        pitch_score, pitch_feedback, avg_pitch, pitch_var = self._analyze_pitch(audio_chunk)
        
        # Pass transcription to pace and filler analysis to avoid re-running Whisper
        pace_score, pace_feedback, speech_rate = self._analyze_pace(audio_chunk, transcription)
        filler_score, filler_feedback, detected_fillers = self._analyze_filler_words(audio_chunk, transcription)
        
        # Calculate overall score
        overall_score = (
            tone_score * self.weights['tone'] +
            pitch_score * self.weights['pitch'] +
            filler_score * self.weights['filler_words'] +
            pace_score * self.weights['pace']
        )
        
        # Create metrics object
        metrics = VerbalMetrics(
            tone_score=tone_score,
            pitch_score=pitch_score,
            filler_words_score=filler_score,
            pace_score=pace_score,
            overall_score=overall_score,
            feedback={
                'tone': tone_feedback,
                'pitch': pitch_feedback,
                'filler_words': filler_feedback,
                'pace': pace_feedback
            },
            detected_fillers=detected_fillers,
            speech_rate=speech_rate,
            avg_pitch=avg_pitch,
            pitch_variance=pitch_var
        )
        
        return metrics
    
    
    def _analyze_tone(self, audio_chunk: np.ndarray) -> Tuple[float, str]:
        """
        Analyze tone quality (emotional warmth, confidence indicators).
        
        Algorithm:
        1. Extract spectral features (MFCCs, spectral centroid)
        2. Calculate energy distribution across frequency bands
        3. Analyze harmonic-to-noise ratio (HNR)
        4. Score based on vocal warmth and clarity
        
        Returns:
            Tuple of (score 0-10, feedback string)
        """
        # Remove silence
        audio_chunk = self._remove_silence(audio_chunk)
        
        if len(audio_chunk) < self.sample_rate * 0.3:  # Less than 300ms of speech
            return 5.0, "Insufficient speech detected"
        
        # Extract MFCCs (Mel-frequency cepstral coefficients)
        mfccs = librosa.feature.mfcc(
            y=audio_chunk,
            sr=self.sample_rate,
            n_mfcc=13
        )
        
        # Calculate spectral centroid (brightness indicator)
        spectral_centroid = librosa.feature.spectral_centroid(
            y=audio_chunk,
            sr=self.sample_rate
        )[0]
        
        # Calculate spectral rolloff (energy distribution)
        spectral_rolloff = librosa.feature.spectral_rolloff(
            y=audio_chunk,
            sr=self.sample_rate,
            roll_percent=0.85
        )[0]
        
        # Calculate zero crossing rate (clarity indicator)
        zcr = librosa.feature.zero_crossing_rate(audio_chunk)[0]
        
        # Energy in different frequency bands
        # Low (80-250 Hz): warmth
        # Mid (250-2000 Hz): clarity
        # High (2000-8000 Hz): brightness
        
        fft = np.abs(librosa.stft(audio_chunk))
        freqs = librosa.fft_frequencies(sr=self.sample_rate)
        
        low_energy = np.mean(fft[(freqs >= 80) & (freqs <= 250)])
        mid_energy = np.mean(fft[(freqs >= 250) & (freqs <= 2000)])
        high_energy = np.mean(fft[(freqs >= 2000) & (freqs <= 8000)])
        
        # Normalize energies
        total_energy = low_energy + mid_energy + high_energy + 1e-6
        low_ratio = low_energy / total_energy
        mid_ratio = mid_energy / total_energy
        high_ratio = high_energy / total_energy
        
        # Calculate harmonic-to-noise ratio (if parselmouth available)
        hnr = self._calculate_hnr(audio_chunk)
        
        # Scoring logic
        # Optimal: balanced energy, good HNR, moderate brightness
        
        tone_score = 10.0
        
        # Penalize extreme spectral characteristics
        avg_centroid = np.mean(spectral_centroid)
        if avg_centroid < 800 or avg_centroid > 4000:
            tone_score -= 2.0  # Too dark or too bright
        
        # Reward balanced energy distribution
        # Optimal: mid_ratio > 0.5 (clarity), some low (warmth)
        if mid_ratio < 0.4:
            tone_score -= 2.5  # Lacks clarity
        if low_ratio < 0.1:
            tone_score -= 1.0  # Lacks warmth
        if high_ratio > 0.4:
            tone_score -= 1.5  # Too harsh
        
        # HNR scoring (higher is better, 10+ is good)
        if hnr is not None:
            if hnr < 5:
                tone_score -= 3.0  # Very noisy/breathy
            elif hnr < 10:
                tone_score -= 1.5  # Somewhat breathy
        
        tone_score = max(0.0, min(10.0, tone_score))
        
        # Add to buffer
        self.tone_buffer.append(tone_score)
        
        # Smooth score
        if len(self.tone_buffer) > 3:
            smoothed_score = np.mean(self.tone_buffer)
            
            if smoothed_score >= 8.0:
                feedback = "Excellent tone! Clear, warm, and confident."
            elif smoothed_score >= 6.0:
                feedback = "Good tone. Maintain clarity and vocal warmth."
            elif smoothed_score >= 4.0:
                feedback = "Tone needs improvement. Speak with more confidence."
            else:
                feedback = "Tone issues detected. Project your voice more clearly."
        else:
            smoothed_score = tone_score
            feedback = "Analyzing vocal tone..."
        
        return smoothed_score, feedback
    
    
    def _analyze_pitch(self, audio_chunk: np.ndarray) -> Tuple[float, str, float, float]:
        """
        Analyze pitch characteristics (fundamental frequency variation).
        
        Algorithm:
        1. Extract F0 (fundamental frequency) using autocorrelation or Praat
        2. Calculate mean pitch and variance
        3. Assess monotony vs. dynamic range
        4. Score based on appropriate variation
        
        Returns:
            Tuple of (score 0-10, feedback string, avg_pitch Hz, pitch_variance)
        """
        # Remove silence
        audio_chunk = self._remove_silence(audio_chunk)
        
        if len(audio_chunk) < self.sample_rate * 0.3:
            return 5.0, "Insufficient speech detected", 0.0, 0.0
        
        # Extract pitch using parselmouth (Praat) or librosa
        if PARSELMOUTH_AVAILABLE:
            pitches = self._extract_pitch_parselmouth(audio_chunk)
        else:
            pitches = self._extract_pitch_librosa(audio_chunk)
        
        # Filter out invalid pitches
        valid_pitches = pitches[(pitches > 50) & (pitches < 500)]
        
        if len(valid_pitches) < 10:
            return 5.0, "Unable to detect clear pitch", 0.0, 0.0
        
        # Calculate statistics
        avg_pitch = np.mean(valid_pitches)
        pitch_std = np.std(valid_pitches)
        pitch_range = np.max(valid_pitches) - np.min(valid_pitches)
        
        # Calculate coefficient of variation (normalized variance)
        pitch_cv = pitch_std / (avg_pitch + 1e-6)
        
        # Scoring logic
        pitch_score = 10.0
        
        # Check if pitch is in optimal range
        if avg_pitch < self.OPTIMAL_PITCH_RANGE[0]:
            pitch_score -= 2.0  # Too low (might sound unconfident)
        elif avg_pitch > self.OPTIMAL_PITCH_RANGE[1]:
            pitch_score -= 1.5  # Too high (might sound tense)
        
        # Assess variation (monotony vs. over-modulation)
        # Optimal CV: 0.08 - 0.20 (natural variation)
        if pitch_cv < 0.05:
            pitch_score -= 3.0  # Too monotonous
            variation_feedback = "monotonous"
        elif pitch_cv < 0.08:
            pitch_score -= 1.5  # Somewhat monotonous
            variation_feedback = "slightly monotonous"
        elif pitch_cv <= 0.20:
            variation_feedback = "good variation"
        else:
            pitch_score -= 2.0  # Over-modulated
            variation_feedback = "excessive variation"
        
        pitch_score = max(0.0, min(10.0, pitch_score))
        
        # Add to buffer
        self.pitch_buffer.append(pitch_score)
        
        # Smooth score
        if len(self.pitch_buffer) > 3:
            smoothed_score = np.mean(self.pitch_buffer)
            
            if smoothed_score >= 8.0:
                feedback = f"Excellent pitch! Natural variation ({variation_feedback})."
            elif smoothed_score >= 6.0:
                feedback = f"Good pitch control. {variation_feedback.capitalize()}."
            elif smoothed_score >= 4.0:
                feedback = f"Pitch {variation_feedback}. Vary your intonation more."
            else:
                feedback = f"Pitch issues: {variation_feedback}. Practice modulation."
        else:
            smoothed_score = pitch_score
            feedback = "Analyzing pitch patterns..."
        
        return smoothed_score, feedback, avg_pitch, pitch_std
    
    
    def _analyze_pace(self, audio_chunk: np.ndarray, transcription: str = None) -> Tuple[float, str, float]:
        """
        Analyze speaking pace (words per minute).
        
        Algorithm:
            1. Detect speech segments (VAD - Voice Activity Detection)
            2. Transcribe using Whisper (if not provided)
            3. Count words and calculate WPM
            4. Score based on optimal pace range
        
        Returns:
            Tuple of (score 0-10, feedback string, speech_rate WPM)
        """
        # Remove silence and get speech duration
        audio_clean = self._remove_silence(audio_chunk)
        speech_duration = len(audio_clean) / self.sample_rate
        
        if speech_duration < 0.5:
            return 5.0, "Insufficient speech for pace analysis", 0.0
        
        # Transcribe audio if not provided
        if transcription is None:
            transcription = self._transcribe_audio(audio_chunk)
        
        if not transcription:
            return 5.0, "Unable to transcribe speech", 0.0
        
        # Count words
        words = transcription.split()
        word_count = len(words)
        
        # Calculate words per minute
        speech_rate = (word_count / speech_duration) * 60
        
        # Update totals
        self.total_words += word_count
        
        # Scoring logic
        # Optimal pace: 140-160 WPM
        
        pace_score = 10.0
        
        if speech_rate < 100:
            pace_score = 4.0  # Too slow
            pace_feedback = "too slow"
        elif speech_rate < 130:
            pace_score = 6.5  # Somewhat slow
            pace_feedback = "slightly slow"
        elif speech_rate <= 170:
            pace_score = 10.0 - abs(speech_rate - 150) / 20  # Optimal range
            pace_feedback = "optimal"
        elif speech_rate <= 190:
            pace_score = 6.5  # Somewhat fast
            pace_feedback = "slightly fast"
        else:
            pace_score = 3.5  # Too fast
            pace_feedback = "too fast"
        
        pace_score = max(0.0, min(10.0, pace_score))
        
        # Add to buffer
        self.pace_buffer.append(pace_score)
        
        # Smooth score
        if len(self.pace_buffer) > 3:
            smoothed_score = np.mean(self.pace_buffer)
            
            if smoothed_score >= 8.5:
                feedback = f"Excellent pace! Speaking at {speech_rate:.0f} WPM ({pace_feedback})."
            elif smoothed_score >= 6.5:
                feedback = f"Good pace ({speech_rate:.0f} WPM). {pace_feedback.capitalize()}."
            elif smoothed_score >= 4.0:
                feedback = f"Pace is {pace_feedback} ({speech_rate:.0f} WPM). Adjust speed."
            else:
                feedback = f"Pace {pace_feedback} ({speech_rate:.0f} WPM). Needs adjustment."
        else:
            smoothed_score = pace_score
            feedback = f"Analyzing pace ({speech_rate:.0f} WPM)..."
        
        return smoothed_score, feedback, speech_rate
    
    
    def _analyze_filler_words(self, audio_chunk: np.ndarray, transcription: str = None) -> Tuple[float, str, List[str]]:
        """
        Detect and count filler words.
        
        Algorithm:
            1. Transcribe using Whisper (if not provided)
            2. Tokenize and match against filler word dictionary
            3. Calculate filler rate (fillers per minute)
            4. Score based on frequency
        
        Returns:
            Tuple of (score 0-10, feedback string, list of detected fillers)
        """
        # Check for sufficient audio/speech before transcribing
        if len(audio_chunk) < self.sample_rate * 0.5:
             return 5.0, "Insufficient audio for filler analysis", []

        # Transcribe audio if not provided
        if transcription is None:
            transcription = self._transcribe_audio(audio_chunk)
        
        if not transcription:
            return 5.0, "Unable to transcribe speech", []
        
        # Normalize transcription
        text_lower = transcription.lower()
        
        # Detect filler words and phrases
        detected_fillers = []
        
        # Check for multi-word phrases first
        for filler in self.FILLER_WORDS:
            if ' ' in filler:  # Multi-word filler
                pattern = r'\b' + re.escape(filler) + r'\b'
                matches = re.findall(pattern, text_lower)
                detected_fillers.extend(matches)
        
        # Check for single-word fillers
        words = re.findall(r'\b\w+\b', text_lower)
        for word in words:
            if word in self.FILLER_WORDS and ' ' not in word:
                detected_fillers.append(word)
        
        # Calculate filler rate (per minute)
        duration = len(audio_chunk) / self.sample_rate
        filler_rate = (len(detected_fillers) / duration) * 60
        
        # Update totals
        self.total_fillers += len(detected_fillers)
        
        # Scoring logic
        # Optimal: < 2 fillers per minute
        # Acceptable: 2-4 per minute
        # Poor: > 4 per minute
        
        if filler_rate <= 1.0:
            filler_score = 10.0
            feedback = "Excellent! Minimal filler words."
        elif filler_rate <= 2.0:
            filler_score = 8.5
            feedback = "Very good. Few filler words detected."
        elif filler_rate <= 3.5:
            filler_score = 6.5
            feedback = "Some filler words detected. Try to reduce them."
        elif filler_rate <= 5.0:
            filler_score = 4.0
            feedback = "Frequent filler words. Practice pausing instead."
        else:
            filler_score = 2.0
            feedback = "Excessive filler words detected. Pause more often."
        
        # Add details about most common fillers
        if detected_fillers:
            from collections import Counter
            common_fillers = Counter(detected_fillers).most_common(3)
            filler_list = ', '.join([f"'{f[0]}' ({f[1]}x)" for f in common_fillers])
            feedback += f" Detected: {filler_list}"
        
        # Add to buffer
        self.filler_buffer.append(filler_score)
        
        # Smooth score
        if len(self.filler_buffer) > 3:
            smoothed_score = np.mean(self.filler_buffer)
        else:
            smoothed_score = filler_score
        
        return smoothed_score, feedback, detected_fillers
    
    
    def _remove_silence(self, audio: np.ndarray, threshold: float = 0.01) -> np.ndarray:
        """Remove silent portions from audio"""
        # Calculate energy
        energy = librosa.feature.rms(y=audio)[0]
        
        # Find non-silent frames
        non_silent = energy > threshold
        
        # Expand mask to include context
        kernel = np.ones(10)
        non_silent = np.convolve(non_silent, kernel, mode='same') > 0
        
        # Extract non-silent audio
        hop_length = 512
        times = librosa.frames_to_samples(np.arange(len(energy)), hop_length=hop_length)
        
        # Create binary mask
        mask = np.zeros(len(audio), dtype=bool)
        for i, is_speech in enumerate(non_silent):
            if is_speech and i < len(times):
                start = times[i]
                end = min(start + hop_length, len(audio))
                mask[start:end] = True
        
        return audio[mask]
    
    
    def _calculate_hnr(self, audio: np.ndarray) -> Optional[float]:
        """Calculate Harmonics-to-Noise Ratio using Praat"""
        if not PARSELMOUTH_AVAILABLE:
            return None
        
        try:
            snd = parselmouth.Sound(audio, sampling_frequency=self.sample_rate)
            harmonicity = call(snd, "To Harmonicity (cc)", 0.01, 75, 0.1, 1.0)
            hnr = call(harmonicity, "Get mean", 0, 0)
            return hnr if not np.isnan(hnr) else None
        except:
            return None
    
    
    def _extract_pitch_parselmouth(self, audio: np.ndarray) -> np.ndarray:
        """Extract pitch using Praat's algorithm (most accurate)"""
        try:
            snd = parselmouth.Sound(audio, sampling_frequency=self.sample_rate)
            pitch = call(snd, "To Pitch", 0.0, 75, 600)
            pitch_values = pitch.selected_array['frequency']
            return pitch_values[pitch_values > 0]
        except:
            return self._extract_pitch_librosa(audio)
    
    
    def _extract_pitch_librosa(self, audio: np.ndarray) -> np.ndarray:
        """Extract pitch using librosa's pyin algorithm"""
        f0, voiced_flag, voiced_probs = librosa.pyin(
            audio,
            fmin=librosa.note_to_hz('C2'),
            fmax=librosa.note_to_hz('C7'),
            sr=self.sample_rate
        )
        return f0[~np.isnan(f0)]
    
    
    def _transcribe_audio(self, audio: np.ndarray) -> str:
        """Transcribe audio using Whisper or fallback method"""
        if not WHISPER_AVAILABLE or self.whisper_model is None:
            return ""
            
        # Ensure 1D array
        if audio.ndim > 1:
            audio = audio.flatten()
            
        if len(audio) < self.sample_rate * 0.1: # Check for extremely short audio
             return ""
        
        try:
            # Check for silence (RMS energy)
            rms = np.sqrt(np.mean(audio**2))
            if rms < 0.0001: # Silence threshold (lowered for better detection)
                return ""

            # Check for NaN or infinite values in audio
            if not np.isfinite(audio).all():
                return ""

            # Whisper expects float32 in [-1, 1]
            max_val = np.max(np.abs(audio))
            
            # Auto-normalize if values look like int16 (e.g. > 1.0)
            if max_val > 1.0:
                # Assume int16 or similar, normalize to [-1, 1]
                audio_normalized = audio / max_val
            elif max_val > 0:
                audio_normalized = audio # Already in range, but maybe low volume
                # Optional: Boost volume if too low but not silent?
                # audio_normalized = audio / max_val # Normalize to max volume
            else:
                return ""
            
            # Final check after normalization
            if not np.isfinite(audio_normalized).all():
                return ""
            
            # Transcribe with prompt to catch filler words
            result = self.whisper_model.transcribe(
                audio_normalized,
                language='en',
                fp16=False,
                verbose=None,  # Suppress all Whisper output
                initial_prompt="Umm, uh, er, ah, like, you know, I mean."
            )
            
            return result['text'].strip()
        except Exception as e:
            # Silently handle all Whisper errors to prevent server crashes
            error_msg = str(e).lower()
            # Don't print errors for known issues that are safe to ignore
            if any(keyword in error_msg for keyword in ["cannot reshape", "nan", "constraint", "logits", "tensor"]):
                return ""
            # Print other unexpected errors for debugging
            print(f"Transcription error: {e}")
            return ""
    
    
    def get_detailed_feedback(self, metrics: VerbalMetrics) -> str:
        """
        Generate comprehensive feedback report.
        
        Args:
            metrics: Verbal communication metrics
            
        Returns:
            Formatted feedback string
        """
        elapsed = time.time() - self.start_time
        avg_filler_rate = (self.total_fillers / elapsed) * 60 if elapsed > 0 else 0
        
        report = f"""
╔════════════════════════════════════════════════════════════════╗
║      AI PUBLIC SPEAKING COACH - VERBAL ANALYSIS REPORT         ║
╠════════════════════════════════════════════════════════════════╣
║ Overall Score: {metrics.overall_score:.1f}/10                                        ║
╠════════════════════════════════════════════════════════════════╣
║ TONE ({metrics.tone_score:.1f}/10)                                                   ║
║ {metrics.feedback['tone']:<60} ║
║                                                                ║
║ PITCH ({metrics.pitch_score:.1f}/10)                                                 ║
║ {metrics.feedback['pitch']:<60} ║
║ Average Pitch: {metrics.avg_pitch:.1f} Hz                                  ║
║ Pitch Variance: {metrics.pitch_variance:.1f}                                       ║
║                                                                ║
║ FILLER WORDS ({metrics.filler_words_score:.1f}/10)                                   ║
║ {metrics.feedback['filler_words']:<60} ║
║ Total Fillers Detected: {self.total_fillers:<10}                            ║
║ Filler Rate: {avg_filler_rate:.1f} per minute                                  ║
║                                                                ║
║ PACE ({metrics.pace_score:.1f}/10)                                                   ║
║ {metrics.feedback['pace']:<60} ║
║ Speaking Rate: {metrics.speech_rate:.1f} words/minute                      ║
║ Total Words: {self.total_words:<10}                                       ║
╚════════════════════════════════════════════════════════════════╝
"""
        return report
    
    
    def cleanup(self):
        """Release resources"""
        pass