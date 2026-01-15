from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import HTMLResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from transformers import ViTImageProcessor, ViTModel
from facenet_pytorch import MTCNN
from PIL import Image
import torch
import torch.nn.functional as F
import os
import io

app = FastAPI()

if not os.path.exists("static"):
    os.makedirs("static")
app.mount("/static", StaticFiles(directory="static"), name="static")

SAVE_DIR = "embedding"
if not os.path.exists(SAVE_DIR):
    os.makedirs(SAVE_DIR)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Sistem berjalan di: {device}")

try:
    # Inisialisasi MTCNN untuk deteksi dan cropping wajah
    mtcnn = MTCNN(
        image_size=224, 
        margin=20,      
        keep_all=False, 
        min_face_size=40,
        device=device
    )
    print("Detektor MTCNN siap.")

    # Inisialisasi Vision Transformer 
    model_name = 'google/vit-base-patch16-224-in21k'
    processor = ViTImageProcessor.from_pretrained(model_name)
    model = ViTModel.from_pretrained(model_name).to(device)
    model.eval()
    print("Model Hugging Face ViT berhasil dimuat.")
except Exception as e:
    print(f"Gagal memuat model: {e}")
    exit()

def get_embedding(image_bytes):
    try:
        image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    except Exception:
        raise ValueError("File bukan gambar yang valid.")
    
    # Deteksi lokasi MTCNN
    boxes, _ = mtcnn.detect(image)
    
    if boxes is None:
        raise ValueError("Wajah tidak terdeteksi dalam gambar!")

    box = boxes[0] 
    x1, y1, x2, y2 = [int(b) for b in box]
    
    
    w, h = x2 - x1, y2 - y1
    pad_x = int(w * 0.1)
    pad_y = int(h * 0.1)
    
    img_w, img_h = image.size
    x1 = max(0, x1 - pad_x)
    y1 = max(0, y1 - pad_y)
    x2 = min(img_w, x2 + pad_x)
    y2 = min(img_h, y2 + pad_y)
    
    
    cropped_face = image.crop((x1, y1, x2, y2))
    inputs = processor(images=cropped_face, return_tensors="pt").to(device)
    
    with torch.no_grad():
        outputs = model(**inputs)
        
        return outputs.last_hidden_state.mean(dim=1).detach().cpu()

@app.get("/", response_class=HTMLResponse)
async def get_index():
    return FileResponse("static/index.html")

@app.get("/users")
def get_users():
    if not os.path.exists(SAVE_DIR):
        return []
    files = os.listdir(SAVE_DIR)
    users = [f.replace(".pt", "") for f in files if f.endswith(".pt")]
    return users

@app.post("/register")
async def register(username: str, file: UploadFile = File(...)):
    if not username or not username.isalnum():
         raise HTTPException(status_code=400, detail="Username harus alfanumerik.")
         
    save_path = os.path.join(SAVE_DIR, f"{username}.pt")
    if os.path.exists(save_path):
         raise HTTPException(status_code=400, detail=f"User '{username}' sudah terdaftar.")

    try:
        print(f"Proses Register: {username}")
        image_bytes = await file.read()
        embedding = get_embedding(image_bytes)
        torch.save(embedding, save_path)
        print(f"Data disimpan: {save_path}")
        return {"status": "success", "message": f"Wajah {username} berhasil didaftarkan"}
    except ValueError as ve:
        raise HTTPException(status_code=400, detail=str(ve))
    except Exception as e:
        print(f"Error: {e}")
        raise HTTPException(status_code=500, detail="Internal Server Error")

@app.post("/login")
async def login(username: str, file: UploadFile = File(...)):
    stored_path = os.path.join(SAVE_DIR, f"{username}.pt")
    if not os.path.exists(stored_path):
        raise HTTPException(status_code=404, detail="User tidak ditemukan")

    try:
        print(f"Proses Login: {username}")
        stored_embedding = torch.load(stored_path, map_location='cpu')
        
        image_bytes = await file.read()
        current_embedding = get_embedding(image_bytes)
        
        if stored_embedding.shape != current_embedding.shape:
             raise HTTPException(status_code=500, detail="Dimensi model tidak cocok")

        # Perhitungan Cosine Similarity antar vektor wajah
        similarity = F.cosine_similarity(current_embedding, stored_embedding).item()
        print(f"Nilai Similarity: {similarity:.4f}")
        
        threshold = 0.85 

        if similarity >= threshold:
            return {"status": "success", "message": "Akses Diterima", "score": round(similarity, 4)}
        else:
            return {"status": "fail", "message": "Akses Ditolak", "score": round(similarity, 4)}
            
    except ValueError as ve:
        raise HTTPException(status_code=400, detail=str(ve))
    except Exception as e:
        print(f"Error Login: {e}")
        raise HTTPException(status_code=500, detail="Internal Server Error")

@app.post("/identify")
async def identify(file: UploadFile = File(...)):
    try:
        if not os.path.exists(SAVE_DIR): return {"status": "fail", "message": "Database Kosong"}
        user_files = [f for f in os.listdir(SAVE_DIR) if f.endswith(".pt")]
        if not user_files: return {"status": "fail", "message": "Database Kosong"}

        image_bytes = await file.read()
        try:
            current_embedding = get_embedding(image_bytes)
        except ValueError:
            return {"status": "fail", "message": "Wajah tidak terdeteksi"}

        best_score = -1.0
        best_user = "Unknown"
        
        for user_file in user_files:
            username = user_file.replace(".pt", "")
            path = os.path.join(SAVE_DIR, user_file)
            try:
                stored_embedding = torch.load(path, map_location='cpu')
                if stored_embedding.shape != current_embedding.shape: continue
                
                score = F.cosine_similarity(current_embedding, stored_embedding).item()
                if score > best_score:
                    best_score = score
                    best_user = username
            except: continue

        threshold = 0.85
        if best_score >= threshold:
            try:
    
                img_pil = Image.open(io.BytesIO(image_bytes)).convert("RGB")
                boxes, _ = mtcnn.detect(img_pil)
                box = boxes[0].tolist() if boxes is not None else [0, 0, 0, 0]
            except:
                box = [0, 0, 0, 0]

            return {
                "status": "success", 
                "match": best_user, 
                "score": round(best_score, 4),
                "box": box
            }
        else:
            return {"status": "fail", "match": "Unknown", "score": round(best_score, 4), "box": [0,0,0,0]}

    except Exception as e:
        print(f"Error Identify: {e}")
        return {"status": "error", "message": str(e)}

if __name__ == "__main__":
    import uvicorn
    print("Menjalankan Face Recognition Server (MTCNN + ViT)")
    uvicorn.run(app, host="127.0.0.1", port=8000)