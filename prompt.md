# Rencana Implementasi: Fitur "Remote Inference Offload" (Google Colab / Remote GPU Worker)

Dokumen ini adalah spesifikasi arsitektur dan panduan implementasi fitur **Remote Inference Offload** pada aplikasi **AnnotationEngine**. Fitur ini memungkinkan pengguna laptop spesifikasi rendah (*low-spec* / tanpa GPU diskrit) menjalankan proses *auto-labeling* menggunakan GPU eksternal (misalnya Google Colab T4 gratis atau server GPU pribadi) melalui protokol HTTP/HTTPS API tanpa menyimpan dataset atau database proyek di server remote.

---

## 1. Latar Belakang & Nilai Arsitektur

- **Masalah:** Pada perangkat tanpa CUDA atau dengan RAM/VRAM terbatas (`is_low_spec() == True` di `annotation_engine/services/device.py`), inferensi model vision (*Grounding DINO*, *YOLO-E*, *MobileSAM*) berjalan di CPU (atau ONNX terkuantisasi) yang jauh lebih lambat dibanding GPU.
- **Solusi:** Menjadikan server remote (misalnya Google Colab GPU T4) sebagai **stateless compute engine** yang hanya menerima gambar terkompresi sementara di RAM, memprosesnya di GPU yang bobot modelnya sudah di-*cache* di VRAM, lalu mengembalikan JSON koordinat ke aplikasi desktop lokal.
- **Prinsip Utama:**
  - **Database SQLite, gambar asli, undo/redo, resume (`engine_done`, `engine_runs`), dan export dataset tetap 100% berjalan lokal** di AnnotationEngine.
  - **Tidak terkait dengan SFTP (`_remoteImageResolver` di `ssh.py`)**: `_remoteImageResolver` berfungsi mengunduh gambar dari *SSH remote project* ke cache lokal. Remote GPU Inference beroperasi secara terpisah di lapisan eksekusi model melalui HTTP/HTTPS API (dan bila suatu saat dibutuhkan untuk server GPU lab/kampus tanpa port publik, dapat ditambahkan SSH port-forwarding secara terpisah).

---

## 2. Arsitektur Komponen

### A. Sisi Server Worker (Google Colab Notebook / FastAPI)
Sediakan satu file template notebook (mis. `colab_worker/annotation_engine_worker.ipynb`) yang menjalankan:
1. **FastAPI + Uvicorn** di atas GPU Colab (T4 16 GB VRAM).
2. **Tunneling Publik Tanpa Akun:** Default menggunakan **Cloudflare Quick Tunnel (`cloudflared`)** agar langsung menghasilkan URL `https://*.trycloudflare.com` tanpa perlu daftar akun/authtoken (dengan `pyngrok` sebagai opsi cadangan).
3. **Keamanan (Wajib):** Generate *random Bearer Token* saat server startup di Colab dan validasi header `Authorization: Bearer <token>` pada setiap endpoint (kecuali jika user eksplisit menonaktifkannya untuk localhost).
4. **In-Memory Model Caching & GPU Lock:**
   - Bobot model dimuat *lazy* saat pertama kali endpoint model tersebut dipanggil dan disimpan di memori/VRAM selama sesi Colab aktif (10–15 detik di awal, selanjutnya ~0.05–0.15 detik/gambar).
   - Lindungi eksekusi GPU dengan `threading.Lock()` (atau lock per model/GPU) agar request yang masuk bersamaan tidak memicu CUDA OOM atau race condition pada state class (`YOLOEService.set_classes`).
5. **Stateless RAM Processing:**
   - Gambar dibaca langsung ke RAM (`PIL.Image.open(io.BytesIO(file_bytes))`), tidak pernah ditulis permanen ke disk Colab, dan langsung dibuang setelah JSON dikembalikan.
6. **Catatan Dependency Colab:**
   - Paket yang harus diinstal di Colab tidak cukup hanya `ultralytics fastapi uvicorn`: wajib sertakan **`python-multipart`** (untuk `UploadFile`/`Form` FastAPI), dan untuk YOLO-E text prompt pastikan fork CLIP Ultralytics tersedia (`git+https://github.com/ultralytics/CLIP.git` sesuai `requirements.txt`).
   - Pastikan handling output `transformers` Grounding DINO membaca `result.get("text_labels") or result.get("labels")` agar kompatibel dengan versi `transformers` bawaan Colab.
   - Mount Google Drive (`drive.mount('/content/drive')`) untuk cache `.pt` / HuggingFace dijadikan **opsi (opsional)** di notebook, bukan wajib, karena I/O Google Drive FUSE terkadang lebih lambat dan memakai kuota Drive user.

### B. Sisi Client Desktop (AnnotationEngine)
Jangan mencampur logika HTTP ke dalam kelas lokal seperti `LocalGroundingDINOService` dengan `if device == "remote"` di tengah kode PyTorch/ONNX. Gunakan **Adapter / Strategy Pattern** agar rapi dan mudah diuji:

#### B0. Ruang Lingkup & Terminologi
- `DEVICE_REMOTE` adalah preferensi yang **dipilih eksplisit** oleh user. `auto` tetap 100% lokal dan **tidak boleh** diam-diam memilih remote (mengirim gambar ke jaringan harus selalu keputusan sadar user).
- URL server dan Bearer token adalah konfigurasi koneksi runtime. URL disimpan di `QSettings`; token disimpan **terenkripsi** memakai konvensi proyek yang sudah ada (`EncryptionManager` / `encode_secret`), bukan plaintext.
- Jangan pernah meneruskan `"remote"` ke Torch, ONNX Runtime, atau Ultralytics. Semua cabang remote harus diperiksa **sebelum** `resolve_device()` / `torch_device()` / `ultralytics_device()`.
- Fase 1 mendukung Grounding DINO, MobileSAM, Prompt OBB, dan YOLO-E mode *text prompts*. YOLO custom, YOLO-E visual reference, DINOv2 keypoints, dan Auto-Segment tetap lokal sampai kontrak Fase 2 tersedia.

1. **Device Registry (`annotation_engine/services/device.py`)**
   - Tambah konstanta `DEVICE_REMOTE = "remote"` dan helper `is_remote_device(preference: str) -> bool`.
   - Update `list_devices()` / `_build_device_list()` agar menyertakan opsi `DeviceOption(id=DEVICE_REMOTE, label="Remote GPU (Colab / API)", is_accelerator=True)` — ditawarkan di semua mesin, termasuk laptop tanpa GPU.
   - Update `resolve_device()`, `describe_device()`, dan `is_accelerator()` agar mengenali `DEVICE_REMOTE` dan **tidak jatuh (fallback) ke CPU/Auto lokal**.
   - `auto_device_id()` / `resolve_device(DEVICE_AUTO)` tetap lokal; `auto` tidak boleh menghasilkan `"remote"`.
   - `torch_device("remote")` dan `ultralytics_device("remote")` harus **raise `ValueError`** (bukan fallback) agar model lokal tidak pernah termuat pada mode remote.

2. **Remote Inference Client & Service Adapters (`annotation_engine/services/remote_inference.py`)**
   - Gunakan `httpx.Client` (sudah ada di `requirements.txt`) dengan *connection pooling* (HTTP keep-alive), connect timeout pendek (mis. 10 detik), read timeout cukup panjang untuk *cold-start* load model pertama kali (mis. 120 detik), serta retry terbatas untuk transient network error.
   - **Satu pemilik HTTP:** `RemoteInferenceClient` adalah satu-satunya yang membuat/menutup `httpx.Client` dan menangani normalisasi URL, Bearer auth, timeout, retry, validasi response, serta klasifikasi error. Adapter tidak boleh membuat client HTTP sendiri.
   - **Lifecycle client:** client dibuat per job/batch dan ditutup di blok `finally` worker, atau ditutup eksplisit lewat `.unload()`; jangan meninggalkan client ber-token hidup tanpa batas.
   - **Kebijakan retry:** hanya untuk kegagalan koneksi dan timeout **sebelum** response diterima. Jangan retry POST yang sudah selesai secara ambigu kecuali API punya idempotency key / request id.
   - **Validasi wajib:** tolak skema selain HTTP(S), redirect ke host lain (agar token tidak bocor), gambar terlalu besar, JSON malformed, `image_size` hilang/tidak cocok, serta geometri yang tidak bisa di-clamp dengan aman.
   - **Preprocessing & Coordinate Rescaling (Kritis!):**
     - Buka gambar di lokal dengan `PIL.ImageOps.exif_transpose(Image.open(image_path)).convert("RGB")` agar orientasi konsisten dengan canvas.
     - Catat ukuran asli **setelah EXIF transpose** `(orig_w, orig_h)`.
     - Resize proporsional ke sisi terpanjang maksimal (mis. `1024px`, atau sesuai preset), simpan sebagai JPEG di `io.BytesIO` (kualitas ~85%, ukuran ~80–150 KB), lalu catat ukuran yang dikirim `(sent_w, sent_h)`.
     - **Transformasi Koordinat:**
       - Jika mengirim prompt box ke server (mis. `MobileSAM`), kalikan koordinat box dengan `(sent_w / orig_w, sent_h / orig_h)` sebelum dikirim.
       - Saat menerima JSON `boxes` / `points` dari server, **kalikan kembali koordinat dengan `(orig_w / sent_w, orig_h / sent_h)`** (dan clamp ke `[0, orig_w]` / `[0, orig_h]`) sebelum dikembalikan ke `AutoAnnotateMixin`.
       - Rescaling memakai dimensi JPEG yang benar-benar dikirim, bukan hanya `image_size` dari server. Jika response menyertakan `image_size`, bandingkan dengan dimensi kirim dan gagal dengan aman bila tidak cocok.
       - Buang box degenerate (`x2 <= x1` / `y2 <= y1`) dan polygon tidak valid sebelum ditulis ke database.
   - Sediakan wrapper class dengan interface yang kompatibel dengan service lokal:
     - `RemoteGroundingDINOService` (`.detect(image_path, prompts, threshold, progress_callback)`, `.unload()`)
     - `RemoteMobileSAMService` (`.segment_labeled(...)`, `.segment_oriented(...)`, `.segment_polygons(...)`, `.unload()`)
     - `RemotePromptObbService` (opsional / dipanggil `runPromptObb` agar 1x upload per gambar)
     - `RemoteYOLOEService` (`.prepare(prompts, ...)`, `.predict(...)`, `.unload()`)
     - (Fase 2) `RemoteYOLOService` & `RemoteDINOv2KeypointService`.

3. **Integrasi Controller & Pengaman `is_low_spec()` (`annotation_engine/ui/main_window_mixins/auto_annotate.py`)**
   - **Wajib perbaiki guard `is_low_spec()`:**
     - Pada `runYolo` dan `runGroundingDINO`, guard saat ini memaksa `device = DEVICE_CPU` dan `low_spec = True` jika `is_low_spec()` bernilai `True`.
     - Ubah menjadi:
       ```python
       if is_low_spec() and not is_remote_device(device):
           device = DEVICE_CPU
           low_spec = True
       ```
     - Pada worker loop (`runGroundingDINO`, `runYolo`, dll.), lewati `with inference_threads(low_spec):` (yang mengimpor `torch`), `maybe_collect_memory()`, dan `retune_threads()` saat `is_remote_device(device)` bernilai `True`.
     - Guard yang sama berlaku untuk `loadYoloModel()` yang saat ini juga memaksa CPU pada mesin low-spec.
     - **Kebijakan kegagalan:** error konfigurasi/autentikasi (URL kosong, 401/403) menggagalkan job **sebelum** memproses gambar; error inferensi per-gambar dicatat lalu batch melanjutkan, konsisten dengan perilaku lokal saat ini. Pembatalan tetap menyimpan hasil gambar yang sudah selesai.
   - **Factory Service di `AutoAnnotateMixin`:**
     - `localGroundingDinoService`, `mobileSamService`, `yoloeService`, dan `yoloService` mengembalikan adapter remote apabila `is_remote_device(device)` bernilai `True`.
     - `runPromptObb` memakai `RemotePromptObbService` (satu upload per gambar) dan tidak boleh meng-instansiasi service lokal/DINO/MobileSAM lokal saat remote.
     - Service lokal tidak boleh menerima `device="remote"`.
   - **Integrasi Resume (`engine_runs` di SQLite):**
     - Di `engine_runs.config`, simpan `device: "remote"` saja; **jangan** simpan URL tunnel atau Bearer token, sehingga ketika sesi Colab restart dan URL berubah, user cukup mengganti URL baru di dialog lalu tetap bisa menekan **Continue / Resume**.
     - Resume membaca URL/token **saat ini** dari `QSettings`/dialog, bukan dari `engine_runs.config`. Resume tanpa URL harus gagal lebih awal dengan pesan yang jelas.

4. **Integrasi UI (`annotation_engine/ui/dialogs/auto_annotate/`)**
   - Di `AutoAnnotateDialog.setupDeviceRow` (`dialog.py`):
     - Ketika `selectedDevice() == DEVICE_REMOTE`, tampilkan baris/panel konfigurasi Remote:
       - Input **Server URL** (disimpan di `QSettings`, mis. `auto_annotate/remote_url`).
       - Input **API Token** (echo mode password + toggle show, disimpan terenkripsi via `EncryptionManager` atau `QSettings` sesuai konvensi proyek).
       - Tombol **Test Connection** yang memanggil `GET /health` secara non-blocking dan menampilkan info GPU server di `device_detail` (mis. `Connected: Tesla T4 (15.0 GB)`).
   - **Penyesuaian Readiness Check di Tiap Tab saat Mode Remote Aktif:**
     - `GroundingDinoTabMixin`: nonaktifkan/abaikan lock `PerformancePreset` lokal untuk remote, atau beri catatan bahwa inferensi berjalan di GPU remote.
     - `MobileSamTabMixin` & `PromptObbTabMixin`: lewati pemeriksaan file lokal `self.sam_model_present()` ketika `is_remote_device(self.selectedDevice())`, dan perbaiki label status `"Grounding DINO: Local"` di `PromptObbTabMixin.refreshPromptObbStatus()` agar mencerminkan mode Remote.
     - `YoloeTabMixin`: pada mode *Text prompts*, lewati pengecekan lokal `_yoloe_model_present` dan `_yoloe_encoder_present` saat Remote aktif (karena model & MobileCLIP encoder berada di Colab).
     - `YoloTabMixin`: tetap **lokal-only** di Fase 1; beri label/catatan jelas bahwa remote YOLO custom baru tersedia di Fase 2.
     - Pastikan tombol Run tetap memvalidasi bahwa **Remote URL** tidak kosong sebelum job dijalankan.
   - **Sinkronisasi state device:**
     - `setupDeviceRow()` membangun tab lebih dulu, jadi setelah baris device dibuat dan setiap kali device berubah, panggil refresh readiness semua tab (`refreshModelStatus`, `refreshYoloeStatus`, `_updateYolo*RunState`, status Prompt OBB, note Grounding DINO).
     - Tampilkan status kesiapan remote: URL terisi/belum, token terisi/belum, dan hasil Test Connection terakhir.
     - Jangan pernah menampilkan atau menulis token ke log/crash message.

---

## 3. Kontrak API FastAPI Minimal

Semua endpoint (kecuali jika auth dinonaktifkan manual) memeriksa `Authorization: Bearer <token>`.

**Privasi & keamanan worker:**
- Worker tidak boleh menyimpan byte gambar yang di-upload ke disk; hanya di RAM dan dibuang setelah response dikirim.
- Worker membatasi ukuran upload dan jumlah piksel, tidak mencatat isi multipart ke log, dan melepas referensi gambar setelah setiap request.
- Semua response image-processing menyertakan `api_version` dan `image_size`, mis.:

  ```json
  {"api_version": "1", "image_size": [width, height]}
  ```

  `image_size` adalah ruang koordinat yang benar-benar dipakai response. Box/point/polygon di luar batas, label kosong, atau score di luar `[0, 1]` harus ditolak atau di-clamp secara eksplisit.
- Error response memakai bentuk stabil: `{"error": {"code": "...", "message": "..."}}`.

**Klasifikasi HTTP untuk client:**
- `401`/`403`: kegagalan autentikasi/konfigurasi — **jangan retry**, gagalkan job.
- `413`: gambar melebihi batas upload.
- `422`: kontrak request/geometri tidak valid.
- `429`/`502`/`503`/`504`: boleh retry terbatas sesuai kebijakan client.

1. **`GET /health`**
   - **Response:** `{"status": "ok", "device": "cuda:0", "gpu_name": "Tesla T4", "vram_gb": 15.0, "loaded_models": ["grounding_dino"]}`
2. **`POST /v1/grounding-dino/detect`**
   - **Request (`multipart/form-data`):** `image` (JPEG bytes), `prompts` (JSON list string), `threshold` (float).
   - **Response:** `{"detections": [{"label": "person", "score": 0.82, "box": [x1, y1, x2, y2]}], "image_size": [w, h], "inference_ms": 84.2}`
3. **`POST /v1/mobile-sam/segment`**
   - **Request (`multipart/form-data`):** `image` (JPEG bytes), `boxes` (JSON list `[x1, y1, x2, y2]`), `labels` (JSON list string), `min_score` (float), `mode` (`"polygon"` | `"oriented"`).
   - **Response:** `{"results": [{"index": 0, "label": "...", "score": 0.91, "points": [[x, y], ...]}], "skipped": [], "image_size": [w, h], "inference_ms": 42.5}`
4. **`POST /v1/prompt-obb/detect`** *(endpoint gabungan untuk `runPromptObb` agar hanya 1x upload per gambar)*
   - **Request (`multipart/form-data`):** `image` (JPEG bytes), `prompts` (JSON list), `threshold` (float), `min_mask_score` (float), `fallback_box` (bool).
   - **Response:** `{"shapes": [{"label": "...", "shape_type": "oriented_rectangle" | "rectangle", "points": [[x, y], ...]}], "fallback_count": 0, "dropped_count": 0, "image_size": [w, h], "inference_ms": 130.0}`
5. **`POST /v1/yoloe/predict`** *(Fase 1: Text prompts)*
   - **Request (`multipart/form-data`):** `image` (JPEG bytes), `model_name` (mis. `"yoloe-26s-seg.pt"`), `prompts` (JSON list), `conf` (float), `iou` (float), `output` (`"polygon"` | `"rectangle"`).
   - **Response:** `{"shapes": [...], "image_size": [w, h], "inference_ms": 55.0}`

Semua endpoint di atas juga mengembalikan `image_size` (dan `api_version`) sesuai aturan privasi/keamanan di atas.

*(Fase 2 menambahkan `/v1/models/check`, `/v1/models/upload`, `/v1/yolo/predict`, `/v1/yoloe/prepare-visual`, dan `/v1/keypoints/transfer`.)*

---

## 4. Pembagian Fase Implementasi

### Fase 1 — MVP (Prioritas Utama & Siap Uji Skripsi)
1. **[SELESAI — Batch 1]** Tambah `DEVICE_REMOTE`, `is_remote_device()`, opsi device remote, dan guard `torch_device`/`ultralytics_device` di `annotation_engine/services/device.py`. Diuji di `smoke_mobile_sam.py` (remote terdaftar, `auto` tidak pernah remote, remote tidak fallback ke CPU, helper lokal menolak remote); seluruh suite offscreen 28/28 hijau.
2. **[SELESAI — Batch 2]** Buat transport `annotation_engine/services/remote_inference.py` (`RemoteConfig`, `RemoteInferenceClient`, `prepare_image`, rescaling koordinat, validasi `image_size`) dengan EXIF transpose, JPEG resize, Bearer auth, retry terbatas, dan `httpx.MockTransport` di `smoke_remote_inference.py`. Adapter `RemoteGroundingDINOService`, `RemoteMobileSAMService`, `RemotePromptObbService`, dan `RemoteYOLOEService` selesai di Batch 3–5.
3. Tambah input Remote URL, API Token, dan tombol **Test Connection** di `AutoAnnotateDialog` (`dialog.py`), serta bypass cek file lokal di tab `GroundingDINO`, `MobileSAM`, `Prompt OBB`, dan `YOLO-E` (text).
4. Perbaiki guard `is_low_spec()` dan bypass `inference_threads` di `AutoAnnotateMixin` (`auto_annotate.py`).
5. Buat template Colab notebook (`FastAPI + Uvicorn + cloudflared + Bearer token + GPU Lock`).
6. Tambah unit/smoke test headless (mock HTTP transport `httpx.MockTransport` untuk memverifikasi rescaling koordinat, auth header, fallback error, dan guard `is_low_spec()`).
7. Tambah uji end-to-end mock untuk setiap adapter Fase 1: pemilihan device remote, tidak ada fallback lokal, token tersimpan terenkripsi, resume dengan URL berubah, klasifikasi timeout/auth, response malformed, scaling EXIF/JPEG, scaling prompt box MobileSAM, dan batch tetap lanjut saat satu gambar gagal.

### Fase 2 — Dukungan Penuh Semua Engine & Optimasi
1. **YOLO Custom `.pt`:** Cek hash SHA-256 ke `/v1/models/check`, upload checkpoint 1x ke `/v1/models/upload` jika belum ada, dan baca metadata `task` + `names` dari server agar checklist label di `YoloTabMixin` terisi tanpa load PyTorch lokal.
2. **YOLO-E Visual Reference & DINOv2 Keypoints:** Upload gambar referensi + koordinat box/keypoint sekali di awal batch untuk menghasilkan `session_id` (cache VPE / feature map di server), lalu kirim gambar target per request.
3. **Auto-Segment Toolbar (`_maybeAutoSegment`):** Izinkan mengikuti device remote jika dikonfigurasi (saat ini hardcode `'auto'`).
4. **Optimasi Throughput & Evaluasi Skripsi:**
   - **Telemetry Latency:** Catat `upload_ms`, `server_inference_ms`, dan `total_ms` di ringkasan akhir job untuk bahan tabel perbandingan performa *Local CPU/ONNX* vs *Remote GPU T4* pada laporan skripsi.
   - **Pipelined Resize (Prefetch 1–2 gambar):** Resize/encode JPEG gambar berikutnya di background sambil menunggu response HTTP gambar sebelumnya.
5. Sebelum mengaktifkan engine remote Fase 2, tetapkan kontrak API eksplisit untuk identitas checkpoint, session visual reference, transfer fitur DINOv2, pembatalan, idempotency, dan eviction cache di server.

### Urutan Batch Build (Fase 1)
1. **Batch 1 — Device semantics** (`device.py` + tes): selesai.
2. **Batch 2 — HTTP transport** (`RemoteInferenceClient`, `RemoteConfig`, validasi URL/response, retry, EXIF/resize/rescale, tes `httpx.MockTransport`): selesai.
3. **Batch 3 — Grounding DINO adapter** (`RemoteGroundingDINOService`: `.detect`, `.unload`, `.health`, validasi `api_version`/`image_size`/box/score, label mapping, rescale koordinat, drop box degenerate, tes mock): selesai.
4. **Batch 4 — MobileSAM & Prompt OBB adapter** (`RemoteMobileSAMService`: `segment_labeled`/`segment_oriented`/`segment_polygons`, scaling prompt box, polygon/oriented, `last_skipped`/`last_skipped_labels`; `RemotePromptObbService`: `/v1/prompt-obb/detect`, fallback/dropped count, validasi `api_version`/`image_size`/shape, tes mock): selesai.
5. **Batch 5 — YOLO-E text adapter** (`RemoteYOLOEService`: `prepare`/`predict`/`unload`/`health`, kirim `model_name`/`prompts`/`conf`/`iou`/`output`, rescale polygon/rectangle, validasi `api_version`/`image_size`/shape, tolak `prepare_visual` di Fase 1, tes mock): selesai.
6. **Batch 6 — Controller integration** (`auto_annotate.py`: factory remote untuk Grounding DINO/MobileSAM/YOLO-E, Prompt OBB remote lewat adapter gabungan, guard `is_low_spec()` tidak memaksa CPU untuk remote, bypass `inference_threads`/`maybe_collect_memory`/`retune_threads`, token terenkripsi via QSettings, cleanup client di `finally`, config `engine_runs` tanpa URL/token, YOLO custom/visual YOLO-E/keypoints/DINOv2 ditolak jelas di Fase 1, tes `smoke_remote_controller.py`): selesai.
7. **Batch 7 — Remote UI** (`dialog.py`: panel Server URL + API Token terenkripsi via `EncryptionManager`, toggle Show/Hide, Test Connection off-thread dengan timeout pendek tanpa retry dan info GPU di `device_detail`, status kesiapan URL/token, payload `remote_url`/`remote_token`, refresh state tab saat device berubah, simpan saat edit/tutup dialog, tes `smoke_remote_ui.py`): selesai.
8. **Batch 8 — Readiness bypass** (`grounding_dino_tab.py`: preset lokal dinonaktifkan + catatan remote, `_lowSpec()` false saat remote; `mobile_sam_tab.py`: status remote + lewati cek file lokal; `prompt_obb_tab.py`: status remote + lewati cek MobileSAM lokal; `yoloe_tab.py`: mode text melewati cek checkpoint/encoder lokal, visual remote dinonaktifkan; `yolo_tab.py`: catatan custom YOLO lokal-only Fase 1; validasi URL kosong sebelum emit di semua tombol Run remote; `dialog.py` helper `_isRemoteMode`/`_warnRemoteUrlMissing` + refresh readiness Grounding DINO; tes `smoke_remote_readiness.py`): selesai.
9. **Batch 9 — Resume & durability** (pembatalan menyimpan gambar selesai & run tetap resumable, resume memakai URL/token baru dari sesi saat ini, resume remote tanpa URL gagal sebelum worker, `engine_runs.config` tetap tanpa secret, error auth/konfigurasi remote menggagalkan seluruh job tanpa lanjut ke gambar berikutnya, error per-gambar tetap dicatat dan batch lanjut; dialog resume memilih device remote; tes `smoke_remote_resume.py`): selesai.
10. **Batch 10 — Colab worker notebook** (`colab_worker/worker_server.py`: FastAPI app dengan Bearer auth constant-time + opsi anonymous localhost, error shape stabil, upload/pixel limit, decode in-memory tanpa disk, lazy model cache + GPU lock, backend Grounding DINO/MobileSAM/YOLO-E/Prompt OBB, validasi & clamp geometri, `api_version`/`image_size`/`inference_ms`; `colab_worker/annotation_engine_worker.ipynb`: install deps + CLIP fork, opsional Drive mount, `%%writefile worker_server.py`, start uvicorn + cloudflared Quick Tunnel dan cetak URL/token acak; tes `smoke_remote_worker.py` dengan `TestClient` + fake backend): selesai.
11. **Batch 11 — Verifikasi penuh** (seluruh smoke offscreen + tes remote + satu uji nyata per engine + `git diff --check`): selesai. Verifikasi nyata: worker FastAPI dijalankan di `127.0.0.1` dengan CUDA RTX 3060 dan model lokal; `GET /health` OK, token salah → 401 `RemoteAuthError`, lalu adapter remote diuji langsung pada gambar nyata — Grounding DINO mengembalikan deteksi `person` (skor 0.79), MobileSAM mengembalikan polygon/oriented/polygon list, Prompt OBB mengembalikan 1 `oriented_rectangle` tanpa fallback, YOLO-E text mengembalikan 1 polygon. Seluruh **34/34** smoke test offscreen hijau dan `git diff --check` bersih.

Setiap batch harus lulus smoke test yang relevan sebelum batch berikutnya dimulai. Perubahan Batch 1 hanya menyentuh `annotation_engine/services/device.py` dan `annotation_engine/tests/smoke_mobile_sam.py`; Batch 2 menambah `annotation_engine/services/remote_inference.py` dan `annotation_engine/tests/smoke_remote_inference.py`; Batch 3 menambah `RemoteGroundingDINOService` beserta tes mock di `smoke_remote_inference.py`; Batch 4 menambah `RemoteMobileSAMService` dan `RemotePromptObbService` beserta tes mock-nya; Batch 5 menambah `RemoteYOLOEService` (text prompts) beserta tes mock-nya; Batch 6 mengubah `annotation_engine/ui/main_window_mixins/auto_annotate.py` dan menambah `annotation_engine/tests/smoke_remote_controller.py`; Batch 7 mengubah `annotation_engine/ui/dialogs/auto_annotate/dialog.py` dan menambah `annotation_engine/tests/smoke_remote_ui.py`; Batch 8 mengubah `dialog.py` serta tab `grounding_dino_tab.py`, `mobile_sam_tab.py`, `prompt_obb_tab.py`, `yoloe_tab.py`, `yolo_tab.py` dan menambah `annotation_engine/tests/smoke_remote_readiness.py`; Batch 9 mengubah `auto_annotate.py` dan `grounding_dino_tab.py` serta menambah `annotation_engine/tests/smoke_remote_resume.py`; Batch 10 menambah `colab_worker/worker_server.py`, `colab_worker/annotation_engine_worker.ipynb`, `colab_worker/__init__.py`, dan `annotation_engine/tests/smoke_remote_worker.py`.
