from flask import Flask, render_template, jsonify
import json
import os

app = Flask(__name__)

# ================= ROUTES =================

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/get_detection")
def get_detection():
    """
    Read real-time detection written by AI (roi_cnn_detect.py)
    """
    if os.path.exists("detection.json"):
        try:
            with open("detection.json", "r") as f:
                return jsonify(json.load(f))
        except:
            return jsonify({"sign": "SAFE", "confidence": 0.0})
    else:
        return jsonify({"sign": "SAFE", "confidence": 0.0})

if __name__ == "__main__":
    app.run(debug=True)
