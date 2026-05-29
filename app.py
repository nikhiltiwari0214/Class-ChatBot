# ============================================
# app.py — Full Chatbot with ML Photo Analysis
# ============================================

from flask import Flask, request, jsonify, render_template
from werkzeug.utils import secure_filename
import json
import os
from ml_analysis import analyse_photo

app = Flask(__name__)

# ---- Folder to save uploaded photos ----
UPLOAD_FOLDER = "uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER

# ---- Allowed image types ----
ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg", "gif"}

def allowed_file(filename):
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS

# ---- Load class data ----
def load_data():
    data_path = os.path.join("data", "classdata.json")
    with open(data_path, "r") as f:
        return json.load(f)

# ---- Show main chat page ----
@app.route("/")
def home():
    return render_template("index.html")


# ============================================
# TEACHER SEARCH
# ============================================
@app.route("/search", methods=["POST"])
def search():
    user_input = request.json.get("query", "").strip().lower()

    if not user_input:
        return jsonify({"answer": "Please type a teacher name or subject."})

    data = load_data()
    teachers = data.get("teachers", [])

    results = []
    for teacher in teachers:
        name    = teacher.get("name", "").lower()
        subject = teacher.get("subject", "").lower()
        if user_input in name or user_input in subject:
            results.append(teacher)

    if results:
        answer = ""
        for t in results:
            answer += f"Name       : {t.get('name', 'N/A')}\n"
            answer += f"Subject    : {t.get('subject', 'N/A')}\n"
            answer += f"Room No    : {t.get('room', 'N/A')}\n"
            answer += f"Phone      : {t.get('phone', 'N/A')}\n"
            answer += f"Experience : {t.get('experience', 'N/A')}\n"
            answer += "─────────────────\n"
        return jsonify({"answer": answer})

    return jsonify({"answer": f"No teacher found for '{user_input}'."})


# ============================================
# STUDENT SEARCH
# ============================================
@app.route("/search-student", methods=["POST"])
def search_student():
    user_input = request.json.get("query", "").strip().lower()

    if not user_input:
        return jsonify({"answer": "Please type a student name."})

    data = load_data()
    students = data.get("students", [])

    results = []
    for student in students:
        name = student.get("name", "").lower()
        roll = student.get("roll", "").lower()
        if user_input in name or user_input in roll:
            results.append(student)

    if results:
        answer = ""
        for s in results:
            answer += f"Name    : {s.get('name', 'N/A')}\n"
            answer += f"Roll No : {s.get('roll', 'N/A')}\n"
            answer += f"Class   : {s.get('class', 'N/A')}\n"
            answer += f"Section : {s.get('section', 'N/A')}\n"
            answer += f"Phone   : {s.get('phone', 'N/A')}\n"
            answer += "─────────────────\n"
        return jsonify({"answer": answer})

    return jsonify({"answer": f"Student '{user_input}' not found."})


# ============================================
# PHOTO UPLOAD + ML ANALYSIS
# ============================================
@app.route("/analyse-photo", methods=["POST"])
def analyse_photo_route():
    # Check if photo was sent
    if "photo" not in request.files:
        return jsonify({"answer": "No photo received. Please select a photo."})

    file = request.files["photo"]

    # Check if file is valid
    if file.filename == "":
        return jsonify({"answer": "No photo selected."})

    if not allowed_file(file.filename):
        return jsonify({"answer": "Please upload a JPG or PNG image only."})

    # Save the uploaded photo
    filename = secure_filename(file.filename)
    filepath = os.path.join(app.config["UPLOAD_FOLDER"], filename)
    file.save(filepath)

    # Run ML analysis on the photo
    result = analyse_photo(filepath)

    # Return the analysis answer
    return jsonify({"answer": result["answer"]})


# ============================================
# START SERVER
# ============================================
if __name__ == "__main__":
    app.run(debug=True)
