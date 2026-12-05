
import subprocess
import webbrowser
import time
from pathlib import Path

project_path = Path(__file__).resolve().parent

python_path = project_path / ".venv" / "Scripts" / "python.exe"

print("=" * 55)
print("    STUDENT PLACEMENT PREDICTION SYSTEM")
print("          USING MACHINE LEARNING")
print("=" * 55)

print("\nStarting Placement Compass...")
print("Loading Machine Learning Model...")

server = subprocess.Popen(
    [str(python_path), str(project_path / "app.py")],
    cwd=project_path
)

try:
    time.sleep(2)

    if server.poll() is not None:
        print("Server failed to start.")
    else:
        webbrowser.open("http://127.0.0.1:5000/")

        print("\nPlacement Compass is running!")
        print("Press Ctrl + C to stop the project.")

        server.wait()

except KeyboardInterrupt:
    print("\nClosing Placement Compass...")

finally:
    if server.poll() is None:
        server.terminate()
        server.wait()
