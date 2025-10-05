"""
Main entry point for the AI Knowledge Base.
"""

import subprocess
import sys
import os

def main():
    """Launch the Streamlit application."""
    # Set environment variables to prevent multiprocessing issues
    os.environ['TOKENIZERS_PARALLELISM'] = 'false'
    os.environ['OMP_NUM_THREADS'] = '1'
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    
    print("Starting AI-Powered Knowledge Base...")
    print("Opening Streamlit interface...")
    print("Press Ctrl+C to stop the server")
    
    try:
        # Use uv to run streamlit
        subprocess.run([
            "uv", "run", "streamlit", "run", "streamlit_app.py",
            "--server.port", "8501",
            "--server.address", "0.0.0.0"
        ])
    except KeyboardInterrupt:
        print("\nServer stopped. Goodbye!")
    except Exception as e:
        print(f"Error starting server: {e}")
        print("Make sure uv is installed and dependencies are available")

if __name__ == "__main__":
    main()