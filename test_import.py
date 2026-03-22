import traceback
import sys

try:
    import mediapipe
    print("SUCCESS")
except Exception as e:
    print("ERROR DETAILS:")
    traceback.print_exc()
