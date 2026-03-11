import os
import warnings

# Suppress ALL progress bars and logs BEFORE any imports
os.environ["TQDM_DISABLE"] = "1"
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
os.environ['GLOG_minloglevel'] = '3'

# Suppress specific warnings
warnings.filterwarnings("ignore")

from flask import Flask, request, jsonify
from flask_cors import CORS
from flask_socketio import SocketIO, emit
import threading
import time
import base64
import numpy as np
import cv2
import io
from PIL import Image

# Import the integrated coach system
from integrated_coach_system import IntegratedSpeakingCoach

app = Flask(__name__)
CORS(app, resources={r"/*": {"origins": "*"}})
# Force threading mode to avoid issues with TensorFlow/MediaPipe
socketio = SocketIO(app, cors_allowed_origins="*", async_mode='threading')

# Global coach instance
coach = None
running = False

@app.route('/api/health', methods=['GET'])
def health_check():
    """Health check endpoint"""
    return jsonify({'status': 'healthy', 'running': running})

@app.route('/api/start', methods=['POST'])
def start_analysis():
    """Initialize the integrated coaching system"""
    global coach, running
    
    try:
        # If already running, just return success (don't reinitialize)
        if running and coach is not None:
            print("Session already running, skipping reinitialization")
            return jsonify({'status': 'success', 'message': 'Analysis already running'})
        
        # If coach exists but not running, just restart the session (REUSE the coach!)
        if coach is not None and not running:
            print("Restarting existing coach session...")
            coach.start_session(enable_audio=True)
            running = True
            print("Coach session restarted successfully.")
            return jsonify({'status': 'success', 'message': 'Analysis restarted'})
        
        # Initialize the coach for the first time
        print("Initializing IntegratedSpeakingCoach...")
        coach = IntegratedSpeakingCoach()
        
        # Start the session with audio enabled
        coach.start_session(enable_audio=True)
        
        running = True
        print("IntegratedSpeakingCoach initialized successfully.")
        
        return jsonify({'status': 'success', 'message': 'Analysis initialized. Waiting for stream...'})
    except Exception as e:
        running = False
        import traceback
        traceback.print_exc()
        return jsonify({'error': str(e)}), 500

@app.route('/api/stop', methods=['POST'])
def stop_analysis():
    """Stop the coaching system but keep it ready for next session"""
    global coach, running
    
    if not running:
        return jsonify({'error': 'No analysis running'}), 400
    
    try:
        running = False
        # DON'T call cleanup() or set coach=None - MediaPipe crashes!
        # Just stop processing and keep the coach ready for next session
        print("Session stopped (coach remains loaded for next session)")
        return jsonify({'status': 'stopped', 'message': 'Analysis stopped'})
    except Exception as e:
        import traceback
        print(f"Error in stop_analysis: {e}")
        traceback.print_exc()
        return jsonify({'error': str(e)}), 500

@app.route('/api/metrics', methods=['GET'])
def get_metrics():
    """Get current analysis metrics (fallback for polling)"""
    global coach, running
    
    if not running or coach is None:
        return jsonify({'error': 'Analysis not running'}), 400
    
    try:
        metrics = coach.get_current_metrics()
        
        if metrics is None:
            return jsonify({'error': 'Metrics not available yet'}), 202
        
        return jsonify(format_metrics(metrics))
    except Exception as e:
        return jsonify({'error': str(e)}), 500

def get_status_from_score(score):
    """Helper to determine status from score"""
    if score >= 8.0:
        return 'good'
    elif score >= 5.0:
        return 'warning'
    else:
        return 'poor'

def format_metrics(metrics):
    """Helper to format metrics for JSON response"""
    return {
        'body_language': {
            'eye_contact': {
                'score': metrics.body_language.eye_contact_score,
                'status': get_status_from_score(metrics.body_language.eye_contact_score),
                'feedback': metrics.body_language.feedback.get('eye_contact', '')
            },
            'facial_expression': {
                'score': metrics.body_language.facial_expression_score,
                'status': get_status_from_score(metrics.body_language.facial_expression_score),
                'feedback': metrics.body_language.feedback.get('facial_expression', '')
            },
            'hand_movement': {
                'score': metrics.body_language.hand_movement_score,
                'status': get_status_from_score(metrics.body_language.hand_movement_score),
                'feedback': metrics.body_language.feedback.get('hand_movement', '')
            },
            'posture': {
                'score': metrics.body_language.posture_score,
                'status': get_status_from_score(metrics.body_language.posture_score),
                'feedback': metrics.body_language.feedback.get('posture', '')
            },
            'overall_score': metrics.body_language.overall_score
        },
        'verbal': {
            'tone': {
                'score': metrics.verbal.tone_score,
                'feedback': metrics.verbal.feedback.get('tone', '')
            },
            'pitch': {
                'score': metrics.verbal.pitch_score,
                'avg_pitch': metrics.verbal.avg_pitch,
                'feedback': metrics.verbal.feedback.get('pitch', '')
            },
            'pace': {
                'score': metrics.verbal.pace_score,
                'wpm': metrics.verbal.speech_rate,
                'feedback': metrics.verbal.feedback.get('pace', '')
            },
            'fillers': {
                'score': metrics.verbal.filler_words_score,
                'count': len(metrics.verbal.detected_fillers),
                'feedback': metrics.verbal.feedback.get('filler_words', '')
            },
            'overall_score': metrics.verbal.overall_score
        },
        'combined_score': metrics.combined_overall_score,
        'grade': metrics.grade,
        'timestamp': metrics.timestamp
    }

# --- SocketIO Events ---

@socketio.on('connect')
def handle_connect():
    print('Client connected')

@socketio.on('disconnect')
def handle_disconnect():
    print('Client disconnected')
    print('DEBUG: Disconnect handled, server should stay running...')

@socketio.on('video_frame')
def handle_video_frame(data):
    global coach, running
    if not running or coach is None:
        return
        
    if not data:
        return

    try:
        # Decode base64 image
        if "," in data:
            header, encoded = data.split(",", 1)
        else:
            encoded = data
            
        image_data = base64.b64decode(encoded)
        image = Image.open(io.BytesIO(image_data))
        frame = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
        
        # Process frame
        metrics = coach.process_external_frame(frame)
        
        if metrics:
            emit('metrics_update', format_metrics(metrics))
            
    except Exception as e:
        import traceback
        print(f"Error processing video frame: {e}")
        traceback.print_exc()

@socketio.on('audio_chunk')
def handle_audio_chunk(data):
    global coach, running
    if not running or coach is None:
        return
        
    if not data:
        return

    try:
        if isinstance(data, bytes):
             audio_data = np.frombuffer(data, dtype=np.float32)
        else:
            audio_data = np.array(data, dtype=np.float32)
        
        coach.process_external_audio(audio_data)
        
    except Exception as e:
        import traceback
        print(f"Error processing audio chunk: {e}")
        traceback.print_exc()

if __name__ == '__main__':
    print("Starting Flask-SocketIO backend server on http://localhost:5000")
    print("CRITICAL: The server will NOT exit after stopping a session!")
    print("Press CTRL+C to quit manually.")
    try:
        socketio.run(app, host='0.0.0.0', port=5000, debug=False, use_reloader=False)
    except KeyboardInterrupt:
        print("\nServer shutdown requested")
    except Exception as e:
        print(f"\n!!! FATAL SERVER ERROR: {e}")
        import traceback
        traceback.print_exc()
    finally:
        print("Server stopped")