import sys
import traceback

print("Testing imports...")
try:
    from integrated_coach_system import IntegratedSpeakingCoach
    print("Import successful.")
except Exception as e:
    print(f"Import failed: {e}")
    traceback.print_exc()
    sys.exit(1)

print("Testing initialization...")
try:
    coach = IntegratedSpeakingCoach()
    print("Initialization successful.")
except Exception as e:
    print(f"Initialization failed: {e}")
    traceback.print_exc()
    sys.exit(1)
