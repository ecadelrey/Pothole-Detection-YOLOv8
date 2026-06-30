from flask import Flask, render_template, request
from ultralytics import YOLO
import os, cv2, uuid, subprocess

app = Flask(__name__)

UPLOAD_FOLDER="static/uploads"
RESULT_FOLDER="static/results"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(RESULT_FOLDER, exist_ok=True)

cv2.setUseOptimized(True)
cv2.setNumThreads(os.cpu_count())

model=YOLO("runs/segment/train-3/weights/best.pt")

TARGET_WIDTH=960
SKIP_FRAME=2

@app.route("/", methods=["GET","POST"])
def index():
    input_file=None
    output_file=None
    filetype=None

    if request.method=="POST" and "file" in request.files:
        file=request.files["file"]
        if file.filename:
            ext=file.filename.split(".")[-1].lower()
            unique=str(uuid.uuid4())+"."+ext
            upload_path=os.path.join(UPLOAD_FOLDER,unique)
            file.save(upload_path)
            input_file=unique

            if ext in ["jpg","jpeg","png"]:
                results=model.predict(upload_path, imgsz=640, conf=0.5, verbose=False)
                cv2.imwrite(os.path.join(RESULT_FOLDER,unique), results[0].plot())
                output_file=unique
                filetype="image"

            elif ext=="mp4":
                cap=cv2.VideoCapture(upload_path)
                fps=cap.get(cv2.CAP_PROP_FPS) or 25
                ow=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                oh=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

                scale=min(1.0, TARGET_WIDTH/ow)
                w=int(ow*scale)
                h=int(oh*scale)

                temp=os.path.join(RESULT_FOLDER,"temp_"+unique)
                final=os.path.join(RESULT_FOLDER,"hasil_"+unique)

                out=cv2.VideoWriter(temp, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w,h))

                frame_id=0
                last=None

                while True:
                    ret,frame=cap.read()
                    if not ret:
                        break

                    if scale!=1.0:
                        frame=cv2.resize(frame,(w,h),interpolation=cv2.INTER_AREA)

                    frame_id+=1

                    if last is not None and frame_id % SKIP_FRAME != 1:
                        out.write(last)
                        continue

                    res=model.predict(frame, imgsz=640, conf=0.5, verbose=False)
                    last=res[0].plot()
                    out.write(last)

                cap.release()
                out.release()

                subprocess.run([
                    "ffmpeg","-y","-i",temp,
                    "-c:v","libx264",
                    "-preset","ultrafast",
                    "-crf","23",
                    "-pix_fmt","yuv420p",
                    "-movflags","+faststart",
                    "-an",
                    final
                ], check=False)

                if os.path.exists(temp):
                    os.remove(temp)

                output_file="hasil_"+unique
                filetype="video"

    return render_template("index.html", input_file=input_file, output_file=output_file, filetype=filetype)

if __name__=="__main__":
    app.run(debug=True)