# ==============================================================================
# PANDUAN & KODE DEPLOYMENT API FERTIFLOW KE RENDER.COM (GRATIS 24 JAM)
# ==============================================================================
# Siapkan 1 folder di laptop berisi 4 file berikut, lalu upload ke GitHub:
#   1. best.pt          -> File model hasil training kamu dari Google Drive (22,5 MB)
#   2. app.py           -> Salin isi bagian [FILE 1: app.py] di bawah ini
#   3. requirements.txt -> Salin isi bagian [FILE 2: requirements.txt] di bawah ini
#   4. Dockerfile       -> Salin isi bagian [FILE 3: Dockerfile] di bawah ini
# ==============================================================================


# ==============================================================================
# [FILE 1: app.py]
# ==============================================================================
import io
import os
import base64
from PIL import Image
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from ultralytics import YOLO

# Muat Model Utama Milikmu (best.pt) dan Model Kawanmu (best (1).pt)
model_utama = YOLO("best.pt") if os.path.exists("best.pt") else None
model_kawan = YOLO("best (1).pt") if os.path.exists("best (1).pt") else None

if model_utama is None and model_kawan is None:
    raise FileNotFoundError("File model best.pt maupun best (1).pt tidak ditemukan!")

app = FastAPI(
    title="FertiFlow Dual-Model YOLOv8 API (24/7 Cloud)",
    description="API Murni Inferensi YOLOv8 untuk Model Utama & Model Kawan",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

def jalankan_inferensi(model_aktif, image: Image.Image, conf: float):
    results = model_aktif.predict(source=image, conf=conf, save=False, verbose=False)
    res = results[0]

    daftar_deteksi = []
    for box in res.boxes:
        cls_id = int(box.cls[0])
        nama_kelas = model_aktif.names[cls_id]
        skor = round(float(box.conf[0]) * 100, 2)
        x1, y1, x2, y2 = [round(float(c), 1) for c in box.xyxy[0]]

        daftar_deteksi.append({
            "penyakit": nama_kelas,
            "akurasi_persen": skor,
            "bbox": [x1, y1, x2, y2]
        })

    daftar_deteksi.sort(key=lambda x: x["akurasi_persen"], reverse=True)

    annotated_bgr = res.plot()
    annotated_rgb = annotated_bgr[:, :, ::-1]
    annotated_pil = Image.fromarray(annotated_rgb)
    buf = io.BytesIO()
    annotated_pil.save(buf, format="JPEG", quality=85)
    img_base64 = base64.b64encode(buf.getvalue()).decode("utf-8")

    return {
        "success": True,
        "jumlah_terdeteksi": len(daftar_deteksi),
        "diagnosa_utama": daftar_deteksi[0] if daftar_deteksi else None,
        "semua_deteksi": daftar_deteksi,
        "annotated_image_base64": f"data:image/jpeg;base64,{img_base64}"
    }

@app.get("/")
def cek_status():
    return {
        "status": "online_24_7",
        "kelas_model_utama": model_utama.names if model_utama else None,
        "kelas_model_kawan": model_kawan.names if model_kawan else None
    }

@app.post("/predict")
async def deteksi_model_utama(file: UploadFile = File(...), conf: float = 0.25):
    if model_utama is None:
        raise HTTPException(status_code=404, detail="Model best.pt tidak tersedia.")
    try:
        image = Image.open(io.BytesIO(await file.read())).convert("RGB")
        return jalankan_inferensi(model_utama, image, conf)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/predict-kawan")
async def deteksi_model_kawan(file: UploadFile = File(...), conf: float = 0.25):
    if model_kawan is None:
        raise HTTPException(status_code=404, detail="Model best (1).pt tidak tersedia.")
    try:
        image = Image.open(io.BytesIO(await file.read())).convert("RGB")
        return jalankan_inferensi(model_kawan, image, conf)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
