"""
PulseCheck AI - Production WSGI Entrypoint
Compatible with Gunicorn (Linux/Cloud) and Waitress (Windows).
"""

from app import app

if __name__ == "__main__":
    try:
        from waitress import serve
        print("Starting production Waitress server on http://localhost:5000...")
        serve(app, host="0.0.0.0", port=5000)
    except ImportError:
        print("Waitress not installed; falling back to development server...")
        app.run(host="0.0.0.0", port=5000)
