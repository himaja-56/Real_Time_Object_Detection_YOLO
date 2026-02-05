from flask import Flask, request, render_template
from ultralytics import YOLO
import os

app = Flask(__name__)
model = YOLO("best.pt")

UPLOAD_FOLDER = "static/uploads"
OUTPUT_FOLDER = "static/results"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(OUTPUT_FOLDER, exist_ok=True)

@app.route("/", methods=["GET", "POST"])
def index():
    if request.method == "POST":
        file = request.files["image"]
        image_path = os.path.join(UPLOAD_FOLDER, file.filename)
        file.save(image_path)

        results = model.predict(
            source=image_path,
            save=True,
            project=OUTPUT_FOLDER,
            name="detect",
            exist_ok=True
        )

        output_image = os.path.join(OUTPUT_FOLDER, "detect", file.filename)
        return render_template("index.html", result=output_image)

    return render_template("index.html", result=None)

if __name__ == "__main__":
    app.run(debug=True)
