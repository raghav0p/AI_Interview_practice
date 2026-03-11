import sys
import os
import time
import numpy as np
import threading

# Add current directory to path
sys.path.append(os.getcwd())

try:
    print("Importing IntegratedSpeakingCoach...")
    from integrated_coach_system import IntegratedSpeakingCoach
    print("Import successful.")
except Exception as e:
    print(f"Import failed: {e}")
    sys.exit(1)

def test_session_cycle():
    print("\n--- Starting Test Cycle ---")
    
    try:
        # Initialize coach
        print("Initializing coach...")
        coach = IntegratedSpeakingCoach()
        
        # Session 1
        print("\nStarting Session 1...")
        coach.start_session(enable_audio=True)
        
        # Simulate data
        print("Simulating data processing...")
        dummy_audio = np.zeros(16000 * 5, dtype=np.float32) # 5 seconds of silence
        dummy_frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        
        # Process frame
        coach.process_external_frame(dummy_frame)
        
        # Process audio (should handle silence gracefully)
        coach.process_external_audio(dummy_audio)
        
        print("Session 1 data processed.")
        time.sleep(1)
        
        # Stop Session (simulated by just not sending data and calling start again later)
        print("Stopping Session 1...")
        
        # Session 2
        print("\nStarting Session 2 (Restart)...")
        coach.start_session(enable_audio=True)
        
        print("Session 2 started. Processing data...")
        coach.process_external_frame(dummy_frame)
        coach.process_external_audio(dummy_audio)
        
        print("Session 2 data processed.")
        
        print("\n--- Test Cycle Completed Successfully ---")
        
    except Exception as e:
        print(f"\n!!! TEST FAILED: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    test_session_cycle()
