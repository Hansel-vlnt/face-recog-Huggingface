
## Fitur Utama

1.  **Registrasi Wajah** (`/register`): Mendaftarkan user baru dengan mengupload foto wajah. Embedding wajah disimpan di server.
2.  **Login Wajah** (`/login`): Verifikasi identitas user dengan membandingkan wajah di kamera dengan database.
3.  **Realtime Scan & Tracking**:
    - Scanning otomatis tanpa henti.
    - Deteksi wajah dan menampilkan nama user di atas kepala (overlay).
    - Indikator visual (Hijau = Dikenali, Merah = Unknown).

## Persyaratan Sistem

- Python 3.8+
- Webcam

## Instalasi

1.  **Clone atau Download** repository ini.
2.  Buat virtual environment (opsional tapi disarankan):
    ```bash
    python -m venv venv
    # Windows
    venv\Scripts\activate
    # Mac/Linux
    source venv/bin/activate
    ```
3.  **Install Library**:
    ```bash
    pip install -r requirements.txt
    ```
    _Pastikan library berikut terinstall:_ `fastapi`, `uvicorn`, `python-multipart`, `torch`, `torchvision`, `transformers`, `facenet-pytorch`, `Pillow`.

## Cara Menjalankan

1.  Jalankan server menggunakan Uvicorn:
    ```bash
    python main.py
    ```
    _Atau command manual:_ `uvicorn main:app --reload`
2.  Server akan berjalan di `http://127.0.0.1:8000`.
3.  Buka browser dan akses alamat tersebut.

## Cara Penggunaan

1.  **Tab Register**:
    - Masukkan nama username.
    - Klik "Ambil Foto".
    - Klik "Daftarkan Wajah".
2.  **Tab Login**:
    - Masukkan username yang ingin dicek (untuk verifikasi 1:1).
    - Ambil foto dan klik "Cek Manual".
3.  **Tab Realtime Scan**:
    - Klik "Mulai Scan Otomatis".
    - Arahkan wajah ke kamera.
    - Sistem akan mendeteksi dan menampilkan nama Anda di atas kepala secara realtime.

