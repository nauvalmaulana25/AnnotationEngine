# Dokumentasi Teknis: Arsitektur & Cara Kerja Semua Mode Auto Annotate

Dokumen ini menjelaskan secara teknis dan mendalam arsitektur, alur eksekusi, parameter, algoritma pemrosesan, manajemen model, serta mekanisme penyimpanan hasil untuk seluruh mode **Auto Annotate** pada **AnnotationEngine Desktop**.

---

## Daftar Isi

1. [Gambaran Umum & Arsitektur Sistem](#1-gambaran-umum--arsitektur-sistem)
2. [Infrastruktur Bersama](#2-infrastruktur-bersama)
   - [Resolusi Perangkat & Preset Performa](#21-resolusi-perangkat--preset-performa)
   - [Manajemen Model & Direktori Penyimpanan](#22-manajemen-model--direktori-penyimpanan)
   - [Resolusi Scope & Gambar (Lokal, DB, SSH)](#23-resolusi-scope--gambar-lokal-db-ssh)
   - [Background Job Queue & Threading](#24-background-job-queue--threading)
   - [Write-Back Hasil, Undo, & Sinkronisasi](#25-write-back-hasil-undo--sinkronisasi)
   - [Checkpoint & Resume (`engine_done` & `engine_runs`)](#26-checkpoint--resume-engine_done--engine_runs)
3. [Detail Cara Kerja Setiap Mode Auto Annotate](#3-detail-cara-kerja-setiap-mode-auto-annotate)
   - [Mode 1: Grounding DINO](#31-mode-1-grounding-dino)
   - [Mode 2: Prompt OBB (Grounding DINO → MobileSAM → Rotated Box)](#32-mode-2-prompt-obb-grounding-dino--mobilesam--rotated-box)
   - [Mode 3: YOLO-E (Text Prompt & Visual Reference)](#33-mode-3-yolo-e-text-prompt--visual-reference)
   - [Mode 4: MobileSAM (Box-Prompted Segmentation)](#34-mode-4-mobilesam-box-prompted-segmentation)
   - [Mode 5: YOLO (Standard Ultralytics Tasks)](#35-mode-5-yolo-standard-ultralytics-tasks)
   - [Mode 6: Keypoints (Localization + DINOv2 / Centroid Transfer)](#36-mode-6-keypoints-localization--dinov2--centroid-transfer)
   - [Mode Terkait di Toolbar: Auto-Segment (Live Mode)](#37-mode-terkait-di-toolbar-auto-segment-live-mode)
4. [Matriks Perbandingan Mode](#4-matriks-perbandingan-mode)
5. [Referensi Berkas Kode Sumber](#5-referensi-berkas-kode-sumber)

---

## 1. Gambaran Umum & Arsitektur Sistem

Seluruh fitur Auto Annotate diorkestrasi antara lapisan antarmuka (UI) dan layanan inferensi (services):

```
┌───────────────────────────────────────────────────────────────────────────┐
│ Toolbar / Menu (Ctrl+Shift+A) / Canvas Signal (Auto-Segment)              │
└───────────────────────────────┬───────────────────────────────────────────┘
                                ▼
┌───────────────────────────────────────────────────────────────────────────┐
│ AutoAnnotateDialog (PySide6 Modal Dialog - 6 Tab + Shared Device Row)     │
│  • Grounding DINO   • Prompt OBB   • YOLO-E                               │
│  • MobileSAM        • YOLO         • Keypoints                            │
└───────────────────────────────┬───────────────────────────────────────────┘
                                │ Qt Signals (payload + device)
                                ▼
┌───────────────────────────────────────────────────────────────────────────┐
│ AutoAnnotateMixin (annotation_engine/ui/main_window_mixins/auto_annotate) │
│  • Flush autosave  • Resolve scope  • Enqueue JobQueue  • Apply results   │
└───────────────────────────────┬───────────────────────────────────────────┘
                                │ Worker Thread (JobQueue / QThread)
                                ▼
┌───────────────────────────────────────────────────────────────────────────┐
│ Inference Services                                                        │
│  • LocalGroundingDINOService  • MobileSAMService   • obb_refine           │
│  • YOLOEService               • YOLOService        • DINOv2KeypointService│
└───────────────────────────────────────────────────────────────────────────┘
```

Sebelum dialog dibuka (`showAutoAnnotate()`), aplikasi memanggil `_flushAutosave()` agar seluruh editan yang masih tertunda di canvas tersimpan ke database SQLite dan file JSON. Saat sebuah project pertama kali dibuka, `_prewarmAutoAnnotate()` menjalankan `prewarm_devices()` di thread terpisah untuk mengimpor `torch` dan mendeteksi daftar perangkat keras terlebih dahulu sehingga pembukaan dialog tetap responsif.

---

## 2. Infrastruktur Bersama

### 2.1 Resolusi Perangkat & Preset Performa

Diatur oleh `annotation_engine/services/device.py` dan `annotation_engine/ui/dialogs/auto_annotate/performance.py`:

- **Pilihan Perangkat (`DEVICE_SETTING_KEY = "auto_annotate/device"`)**:
  - `auto` (`DEVICE_AUTO`): Memilih `cuda:0` jika CUDA tersedia dan `device_count() > 0`, lalu `mps` (Apple GPU), lalu `cpu` (`DEVICE_CPU`).
  - `cuda:<index>`, `mps`, atau `cpu`: Pilihan eksplisit. Jika perangkat yang tersimpan tidak lagi tersedia, `resolve_device()` otomatis fallback ke CPU.
  - Untuk Ultralytics, `ultralytics_device()` mengonversi `"cuda:0"` menjadi integer `0`, sementara `"cpu"`/`"mps"` tetap string.
- **Deteksi Hardware Low-Spec (`detect_hardware_profile()` & `is_low_spec()`)**:
  Suatu mesin dikategorikan **low-spec** jika memenuhi salah satu kondisi:
  1. Tidak memiliki CUDA (`has_cuda == False`)
  2. VRAM CUDA `< 4.0 GB` (`LOW_SPEC_MIN_VRAM_GB = 4.0`)
  3. Total RAM sistem terdeteksi `> 0` dan `< 8.0 GB` (`LOW_SPEC_MIN_RAM_GB = 8.0`)
- **Perilaku Preset `low_spec`**:
  - Pada mesin low-spec, kontrol preset di UI (pada tab Grounding DINO dan YOLO) **dikunci** ke mode `Low-spec (safer)` dan pada saat eksekusi `runGroundingDINO` / `runYolo` / `loadYoloModel`, perangkat dipaksa ke `DEVICE_CPU`.
  - Context manager `inference_threads(low_spec)` menyetel `torch.set_num_interop_threads(1)`, dan jika `low_spec=True`, membatasi intra-op threads ke `max(1, min(cpu_count - 1, 4))` (`LOW_SPEC_MAX_THREADS = 4`) agar UI tidak membeku.
  - Setelah job `low_spec` selesai, service memanggil `unload()` + `gc.collect()` + `torch.cuda.empty_cache()` untuk membebaskan memori.
- **CUDA Out-of-Memory Fallback**:
  `MobileSAMService`, `YOLOService`, dan `YOLOEService` menangkap eksepsi OOM (`OutOfMemoryError`, `CudaOutOfMemoryError`, atau pesan mengandung `"out of memory"`), memindahkan model ke CPU (`_release_cuda`), lalu mengulang prediksi gambar tersebut di CPU.

### 2.2 Manajemen Model & Direktori Penyimpanan

Diatur oleh `annotation_engine/config.py` dan `annotation_engine/services/model_manager.py`:

- **Lokasi Model**: `MODELS_DIR = ~/Documents/AnnotationEngine/models` (dimigrasi otomatis dari lokasi lama `APP_DATA_DIR/models` saat modul config dimuat).
- **Unduhan Atomik**: Semua fungsi unduhan (`download_mobile_sam`, `download_yolo_model`, `download_yoloe_text_encoder`) menulis byte ke file sementara `*.part`, memverifikasi `content-length` dan/atau ukuran byte eksak (`MOBILE_SAM_SIZE`, `YOLO_PRESET_SIZES`, `YOLOE_TEXT_ENCODERS`), lalu melakukan `os.replace()` ke file target.
- **Konfigurasi Ultralytics**: `configure_ultralytics_weights_dir()` mengatur `ultralytics.utils.SETTINGS["weights_dir"] = str(MODELS_DIR)` supaya aset Ultralytics tidak terunduh ke working directory proses.
- **Pemisahan Checkpoint**: `list_yolo_models()` mengecualikan `mobile_sam.pt` (`NON_YOLO_CHECKPOINTS`) dan prefix `yoloe*`; `list_yoloe_models()` hanya mengambil prefix `yoloe*`.

### 2.3 Resolusi Scope & Gambar (Lokal, DB, SSH)

- **Scope Gambar (`_resolveScopeImageIds`)**:
  - `current`: Hanya `self.current_image_id`.
  - `selected`: ID gambar yang dipilih di sidebar grid (`getSelectedImageIds()`), difilter agar tetap berada dalam `current_project_id`.
  - `unannotated`: Mengambil dari `unannotated_image_ids(project_id)` — yakni gambar project yang tidak memiliki satupun shape tersimpan di tabel `annotations`.
  - `all`: Seluruh gambar dalam project (khusus MobileSAM, `"all"` berarti seluruh gambar yang sudah memiliki entri di `get_project_annotations()`).
- **Resolusi Path di Worker (`_resolveJobTasks`)**:
  Menggunakan `_remoteImageResolver(project_id)` yang thread-safe:
  - **Project lokal**: Mengembalikan path absolut dari `resolve_image_path()`.
  - **Project DB-backed (`storage == 'db'`)**: Menulis blob gambar dari `image_blobs` ke scratch cache `DB_IMAGE_CACHE_DIR`.
  - **Project SSH**: Membuka koneksi `SSHClient` khusus milik thread worker, mengunduh file ke staging `<local_path>.fetch.<thread_id>`, melakukan `os.replace` ke cache lokal project, dan mengisi metadata dimensi (`_backfillFromFile`) jika belum ada.
  - Gambar yang gagal diambil dicatat dalam daftar `unavailable` dan dilewati tanpa menggagalkan keseluruhan batch.

### 2.4 Background Job Queue & Threading

Diatur oleh `annotation_engine/services/job_queue.py` dan `annotation_engine/ui/main_window_mixins/jobs.py`:

- Seluruh proses inferensi dan unduhan model dijalankan via `_runBackgroundJob()` yang memasukkan job ke `JobQueue`.
- `JobQueue` mengeksekusi `JobWorker` pada `QThread` baru secara berurutan berdasarkan prioritas (`_process_queue`).
- Selama berjalan, kontrol UI tab terkait dinonaktifkan (`set*Running(True)`) dan progress bar modal `AutoAnnotateDialog` diperbarui via `progress_callback(percent, message)`.
- Pembatalan job menandai `JobWorker._cancelled = True`; pada pemanggilan `progress_callback` berikutnya, worker melempar `InterruptedError("Job cancelled")` sehingga proses berhenti bersih.

### 2.5 Write-Back Hasil, Undo, & Sinkronisasi

Terdapat dua jalur penulisan hasil anotasi (di `_applyGeneratedShapes`, `_applyMobileSamResult`, `_applyKeypointResult`, dan loop worker Grounding DINO / YOLO):

1. **Gambar yang sedang dibuka (`image_id == current_image_id`)**:
   - Ditambahkan atau diganti melalui `self.canvas.appendShapes(...)` atau `self.canvas.applyShapes(...)`, sehingga **dapat di-undo dengan `Ctrl+Z`**.
   - Segera dipersistenkan dengan `self.saveAnnotation(silent=True)`.
2. **Gambar lain dalam batch (`image_id != current_image_id`)**:
   - Ditulis langsung ke database dan file disk melalui `_saveShapesForImage(image, shapes)`:
     - Membangun payload format LabelMe (`build_labelme_payload`).
     - Menyimpan ke SQLite (`save_annotation`) dan menandai `has_annotation = 1` (`update_image`).
     - Jika fitur **Backup** aktif pada project (`get_project_backup`), menulis file `<project>/labels/<stem>.json` (`_writeLabelFile`).
   - Di akhir job, `_syncGridAnnotations()` menyegarkan overlay anotasi di sidebar image grid.

### 2.6 Checkpoint & Resume (`engine_done` & `engine_runs`)

Digunakan oleh **Grounding DINO** dan **YOLO** agar batch besar yang terinterupsi (dibatalkan atau crash) dapat dilanjutkan:

- Tabel `engine_runs` menyimpan `project_id`, `engine` (`"grounding_dino"` atau `"yolo"`), `config` (JSON berisi parameter run), `image_order` (urutan ID gambar), dan `status` (`'running' | 'completed' | 'cancelled'`).
- Tabel `engine_done` mencatat `(project_id, engine, image_id)` setiap kali satu gambar selesai diproses (`upsert_engine_done`).
  - Untuk Grounding DINO, key `engine` adalah `"grounding_dino"`.
  - Untuk YOLO, key `done_key` bersifat per-checkpoint: `yolo:<nama_file_model.pt>` (atau `"yolo"` jika nama kosong) via `yolo_engine_key()`.
- Saat tab dibuka kembali (`_offerGroundingDinoResume` / `_offerYoloResume`), jika ditemukan `engine_runs` berstatus `'running'` yang masih memiliki sisa gambar belum ada di `engine_done`, dialog menawarkan **Continue**, **Start over** (menghapus `engine_done` dan menandai run `'cancelled'`), atau **Cancel**.
- Gambar yang sedang terbuka di canvas selalu diproses dan ditandai `upsert_engine_done` di callback `on_done` pada main thread.

---

## 3. Detail Cara Kerja Setiap Mode Auto Annotate

### 3.1 Mode 1: Grounding DINO

**Tujuan**: Deteksi objek *zero-shot* berbasis prompt teks yang menghasilkan bounding box axis-aligned (`rectangle`).

- **File Terkait**:
  - UI Tab: `annotation_engine/ui/dialogs/auto_annotate/grounding_dino_tab.py`
  - Service: `annotation_engine/services/grounding_dino.py` (`LocalGroundingDINOService`)
  - Orkestrasi: `annotation_engine/ui/main_window_mixins/auto_annotate.py` (`runGroundingDINO`)

- **Model & Dependensi**:
  - Model ID: `IDEA-Research/grounding-dino-tiny` via `transformers` (`AutoProcessor` & `AutoModelForZeroShotObjectDetection`).
  - Bobot diunduh otomatis oleh `transformers` dari Hugging Face Hub (dapat memakai `hf_api_key_encrypted` dari pengaturan jika tersedia).
  - Instance service di-cache pada `self._local_grounding_dino[(device, low_spec)]`.

- **Parameter UI**:
  - **Prompts**: Daftar label dipisahkan koma (mis. `person, car, dog`).
  - **Confidence (`threshold`)**: `0.00 – 1.00` (default `0.30`). *Catatan: `text_threshold` di service disetel tetap `0.25`.*
  - **Images (`scope`)**: `Current image`, `Selected images`, `Unannotated images (N)`, `All images`.
  - **Performance**: `Standard` atau `Low-spec (safer)`.

- **Alur Kerja Teknis**:
  1. **Normalisasi Prompt**: Semua prompt dibersihkan, di-lowercase dalam dict `folded` (`{lower: original}`), lalu digabungkan menjadi **satu query teks tunggal** berformat `"cat. dog."`. Ini membuat multi-label tetap dieksekusi dalam **1 forward pass** saja.
  2. **Preprocessing Gambar**:
     - Gambar dibuka sebagai RGB via PIL.
     - Jika `low_spec=False`: menggunakan ukuran default processor (`800/1333`).
     - Jika `low_spec=True`: processor diberi `size={"shortest_edge": 384, "longest_edge": 640}` (`LOW_SPEC_SIZE`), mengurangi jumlah patch sekitar ~4x lipat.
  3. **Inferensi & Post-Processing**:
     - Forward pass di dalam `torch.inference_mode()`.
     - `processor.post_process_grounded_object_detection(..., threshold=threshold, text_threshold=0.25, target_sizes=[(height, width)])` memetakan kotak kembali ke koordinat piksel asli gambar.
     - `_resolve_label()` memetakan `text_labels` kembali ke casing asli prompt pengguna. Jika Grounding DINO menggabungkan dua prompt berdekatan (mis. `"chair table"`), prompt pertama yang cocok dalam urutan input yang dipilih.
  4. **Konversi Shape & Write-Back**:
     - Setiap deteksi diubah oleh `_promptShapes()` menjadi `shape_type: "rectangle"` dengan `points: [[x1, y1], [x2, y2]]`.
     - Untuk gambar non-aktif, hasil langsung ditulis per gambar ke DB/JSON dan dicatat di `engine_done` agar aman terhadap interupsi.
     - Untuk gambar aktif, hasil disimpan sementara di `current_shapes` dan diterapkan di `on_done` lewat `canvas.appendShapes()`.
     - Jika `low_spec=True`, model di-`unload()` setelah seluruh gambar selesai.

---

### 3.2 Mode 2: Prompt OBB (Grounding DINO → MobileSAM → Rotated Box)

**Tujuan**: Menghasilkan **Oriented Bounding Box (`oriented_rectangle`)** dari prompt teks melalui pipeline 3 tahap tanpa melatih detektor OBB khusus.

- **File Terkait**:
  - UI Tab: `annotation_engine/ui/dialogs/auto_annotate/prompt_obb_tab.py`
  - Service: `LocalGroundingDINOService`, `MobileSAMService.segment_oriented()`, `annotation_engine/services/obb_refine.py`
  - Orkestrasi: `annotation_engine/ui/main_window_mixins/auto_annotate.py` (`runPromptObb`)

- **Model yang Dibutuhkan**:
  1. Grounding DINO lokal (`IDEA-Research/grounding-dino-tiny`).
  2. MobileSAM (`mobile_sam.pt`, ~39 MB — akan ditawarkan untuk diunduh jika belum ada).

- **Parameter UI**:
  - **Prompts**: Daftar prompt dipisahkan koma (+ tombol `Use project labels` untuk mengisi dari label project).
  - **Confidence (`threshold`)**: Batas skor minimum Grounding DINO (`0.00 – 1.00`, default `0.30`).
  - **Min mask confidence (`min_mask_score`)**: Batas skor minimum mask MobileSAM (`0.00 – 1.00`, default `0.25`).
  - **Keep the Grounding DINO box when no mask is found (`fallback_box`)**: Default aktif (`True`).
  - **Images (`scope`)**: `Current image`, `Selected images`, `All project images`.

- **Alur Kerja Teknis (Per Gambar)**:
  1. **Tahap 1 — Deteksi Proposal (0% – 45% progress gambar)**:
     `detector.detect(image_path, prompts, threshold)` menghasilkan daftar bounding box axis-aligned `[x1, y1, x2, y2]` beserta labelnya.
  2. **Tahap 2 — Segmentasi Mask (`segment_oriented`, 45% – 100% progress gambar)**:
     - Seluruh box proposal dikirim ke `MobileSAMService.segment_from_boxes(..., min_score=min_mask_score)`.
     - Di internal Ultralytics, prediksi dipanggil dengan `conf=0.0` agar Ultralytics tidak memotong daftar mask (menjaga kesesuaian indeks 1-to-1 antara box dan mask), lalu penyaringan skor dilakukan manual oleh `_scoreMask()` terhadap `min_mask_score`.
  3. **Tahap 3 — Fitting & Kanonisasi Oriented Box (`mask_to_oriented_points` & `obb_refine.py`)**:
     - Untuk setiap mask biner (`> 0.5`):
       - `cv2.findContours(..., cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)` mencari kontur eksternal terbesar.
       - Kontur dengan luas `< MIN_MASK_AREA` (`16.0` px²) diabaikan untuk membuang noise/speckle.
       - `cv2.minAreaRect(contour)` menghitung rotated rectangle berluas minimum, lalu `cv2.boxPoints()` mengekstrak 4 titik sudutnya.
     - **Pengurutan Sudut Kanonik (`canonical_oriented_points`)**:
       Di LabelMe, panah arah objek selalu digambar sepanjang sisi pertama (`points[0] -> points[1]`). Agar arah panah konsisten dan invarian terhadap rotasi kecil:
       1. 4 titik sudut diurutkan berdasarkan sudut polar (`arctan2`) terhadap pusatnya membentuk ring tertutup.
       2. Dihitung panjang keempat sisi. Sisi dengan panjang dalam rasio `longest_length / 1.02` (`SQUARE_TOLERANCE = 1.02`) dianggap sama panjang.
       3. Sisi terpanjang dipilih sebagai sisi pertama (`points[0] -> points[1]`) dengan aturan tie-break: mengutamakan vektor yang mengarah ke kanan (`dx > 1e-6`), atau jika hampir vertikal (`|dx| <= 1e-6`), mengarah ke bawah (`dy > 0`). Jika sisi terpilih mengarah berlawanan, indeks digeser ke sisi sejajarnya `(longest + 2) % 4`.
     - Hasil akhir berupa shape `oriented_rectangle` melalui `oriented_shape(label, corners)`.
  4. **Mekanisme Fallback**:
     Jika suatu box tidak menghasilkan mask yang valid atau berada di bawah `min_mask_score`:
     - Jika `fallback_box=True`: dibuat shape `rectangle` axis-aligned biasa dari kotak Grounding DINO (`fallback_rectangle_shape`) dan dicatat ke `fallback_count`.
     - Jika `fallback_box=False`: objek tersebut diabaikan dan dicatat ke `dropped_count`.

---

### 3.3 Mode 3: YOLO-E (Text Prompt & Visual Reference)

**Tujuan**: Deteksi dan segmentasi instans *open-vocabulary* menggunakan Ultralytics `YOLOE`, baik melalui deskripsi teks maupun contoh visual (*few-shot*).

- **File Terkait**:
  - UI Tab: `annotation_engine/ui/dialogs/auto_annotate/yoloe_tab.py`
  - Service: `annotation_engine/services/yoloe_service.py` (`YOLOEService`)
  - Referensi Helper: `annotation_engine/services/keypoint_references.py`
  - Orkestrasi: `annotation_engine/ui/main_window_mixins/auto_annotate.py` (`runYoloe`)

- **Model & Aset**:
  - Checkpoint YOLO-E: Preset bawaan `yoloe-26n-seg.pt` (~11.7 MB) dan `yoloe-26s-seg.pt` (~31.1 MB), atau file `.pt` custom via tombol `Browse…`.
  - Text Encoder (khusus mode Text Prompts):
    - Untuk `yoloe-26*` / default: `mobileclip2_b.ts` (~254 MB, variant `mobileclip2:b`).
    - Untuk `yoloe-11*` / `yoloe-v8*`: `mobileclip_blt.ts` (~600 MB, variant `mobileclip:blt`).

- **Parameter UI**:
  - **Prompt source**: `Text prompts` (`mode='text'`) atau `Visual reference` (`mode='visual'`).
  - **Output**: `Polygons (masks)` (`polygon`) atau `Rectangles (boxes)` (`rectangle`).
  - **Confidence (`conf`)**: Default `0.25`.
  - **IoU (`iou`)**: Default `0.45`.
  - **Images (`scope`)**: `Current image`, `Selected images`, `All project images`.

- **Alur Kerja Teknis**:
  Terdapat tahap persiapan sekali jalan di awal batch (`0% – 15%` progress) sebelum loop inferensi gambar (`15% – 100%`):

  - **Cabang A: Mode Text Prompts (`prepare`)**:
    1. `sanitize_prompts()` membersihkan dan menghapus duplikat prompt.
    2. `ensure_yoloe_text_encoder()` memastikan file `.ts` MobileCLIP tersedia di `MODELS_DIR`.
    3. `_cache_text_encoder()` menyematkan `MobileCLIPTS` langsung ke `model.model.clip_model` agar tidak dimuat ulang pada perubahan prompt berikutnya.
    4. `model.model.get_text_pe(labels, cache_clip_model=True)` menghitung *text prompt embeddings*, lalu `model.set_classes(labels, embeddings)` menginstalnya ke head model.

  - **Cabang B: Mode Visual Reference (`prepare_visual`)**:
    1. Mengambil semua gambar referensi yang dicentang pada `ReferenceListWidget` (pilihan disimpan per-project di `QSettings`).
    2. Setiap referensi dibangun melalui `build_reference()` → `materialise_reference()` → `visual_prompt_specs()`.
    3. **Pentingnya Bounding Box untuk SAVPE**: Meskipun objek referensi digambar sebagai polygon, `visual_prompt_specs()` selalu mengirimkan `bbox` (`[x1, y1, x2, y2]`) ke `YOLOEVPSegPredictor` (`predictor.set_prompts({"bboxes": bboxes, "cls": classes})` lalu `predictor.get_vpe(image_path)`). Modul SAVPE (*Semantic-Activated Visual Prompt Encoder*) di Ultralytics mengagregasi fitur di dalam area kotak penuh; memakai mask poligon sempit menyebabkan penurunan confidence drastis.
    4. **Few-Shot Averaging**: Jika lebih dari satu gambar referensi dicentang dan semuanya memiliki himpunan label yang sama persis (`set(spec["labels"]) == set(first_labels)`), embedding VPE dari tiap referensi disejajarkan per kelas lalu dirata-ratakan (`torch.stack(aligned).mean(dim=0)`). Jika himpunan label antar referensi tidak cocok, sistem fallback menggunakan referensi pertama dengan peringatan di log.
    5. Hasil embedding diinstal via `model.model.set_classes(classes, vpe)` dan `model.predictor = None` di-reset agar predictor lama yang menyimpan prompt sebelumnya tidak terpakai ulang.

  - **Inferensi & Konversi Output (`predict` & `_shapes_from_result`)**:
    - Setiap gambar target diprediksi dengan `self._model.predict(source=..., conf=conf, iou=iou)`.
    - Jika `output == "rectangle"`, seluruh `boxes.xyxy` dikonversi ke shape `rectangle`.
    - Jika `output == "polygon"`, setiap kontur di `masks.xy` yang memiliki `>= 3` titik (`MIN_POLYGON_POINTS = 3`) dikonversi ke shape `polygon`. Jika checkpoint tidak menghasilkan mask (model deteksi saja), otomatis fallback ke `_rectangle_shapes()`.

---

### 3.4 Mode 4: MobileSAM (Box-Prompted Segmentation)

**Tujuan**: Mengonversi bounding box (`rectangle`) yang sudah ada menjadi mask segmentasi `polygon` secara batch.

- **File Terkait**:
  - UI Tab: `annotation_engine/ui/dialogs/auto_annotate/mobile_sam_tab.py`
  - Service: `annotation_engine/services/mobile_sam.py` (`MobileSAMService`)
  - Orkestrasi: `annotation_engine/ui/main_window_mixins/auto_annotate.py` (`runMobileSam`, `_applyMobileSamResult`)

- **Model**: `mobile_sam.pt` (`40,728,226` bytes / ~39 MB) melalui `ultralytics.SAM`.

- **Parameter UI**:
  - **Source**: `Boxes in the current image` (`existing`), `Boxes in selected images` (`selected`), atau `All annotated images` (`all`).
  - **Labels**: Checklist label project. Label baru otomatis tercentang.
  - **Min mask confidence (`iou_threshold` di payload)**: `0.00 – 1.00` (default `0.25`). Ini adalah batas skor kepercayaan mask, bukan threshold IoU NMS.
  - **Remove source boxes after segmentation (`remove_boxes`)**: Default aktif (`True`).

- **Alur Kerja Teknis**:
  1. **Seleksi Prompt (`_boxMatchesLabels`)**:
     Hanya shape dengan `shape_type == 'rectangle'` dan label termasuk dalam checklist yang diambil sebagai box prompt. Shape bertipe `polygon` sengaja diabaikan agar tidak tersegmentasi ulang jika dijalankan berkali-kali.
  2. **Inferensi MobileSAM (`segment_labeled`)**:
     - Gambar dibaca dengan OpenCV (`cv2.imread`, BGR) dan diprediksi via `model.predict(source=image, bboxes=prompts, conf=0.0)`.
     - Penggunaan `conf=0.0` mencegah Ultralytics menghapus mask secara diam-diam sehingga urutan mask tetap sejajar dengan urutan `boxes` sumber.
     - `_scoreMask()` memeriksa `boxes.conf` (jika tersedia) terhadap `min_score`. Mask di bawah batas diubah menjadi array nol dan indeksnya dicatat ke `last_skipped_labels`.
  3. **Konversi Mask ke Polygon (`mask_to_polygon`)**:
     - Mask biner (`> 0.5`) dicari kontur eksternalnya (`cv2.findContours`).
     - Kontur terbesar diambil jika luasnya `>= 16.0` px² (`MIN_MASK_AREA`).
     - Kontur disederhanakan dengan algoritma Douglas-Peucker (`cv2.approxPolyDP`) memakai `epsilon = 0.002 * arcLength` (`CONTOUR_EPSILON_RATIO = 0.002`), dan wajib memiliki minimal 3 titik.
  4. **Penulisan Hasil & Deduplikasi (`_applyMobileSamResult`)**:
     - Jika `remove_boxes=True`, hanya rectangle sumber yang benar-benar menghasilkan mask valid yang dihapus (diidentifikasi berdasarkan object identity `id(shape)` agar aman). Polygon manual tidak pernah dihapus.
     - Sebelum menambahkan polygon baru, `_hasEquivalentPolygon()` memeriksa apakah sudah ada polygon dengan label sama yang keempat koordinat bounding box-nya (`[min_x, min_y, max_x, max_y]`) berada dalam selisih `<= 2.0` px (`POLYGON_MATCH_TOLERANCE`). Ini mencegah duplikasi saat `remove_boxes=False`.

---

### 3.5 Mode 5: YOLO (Standard Ultralytics Tasks)

**Tujuan**: Menjalankan checkpoint YOLO standar (`.pt`) untuk berbagai tugas bawaan Ultralytics: Deteksi, Segmentasi, Pose, dan Oriented Bounding Box.

- **File Terkait**:
  - UI Tab: `annotation_engine/ui/dialogs/auto_annotate/yolo_tab.py`
  - Service: `annotation_engine/services/yolo_service.py` (`YOLOService`)
  - Orkestrasi: `annotation_engine/ui/main_window_mixins/auto_annotate.py` (`loadYoloModel`, `runYolo`)

- **Model Preset & Custom**:
  - Preset: `yolo11n.pt`, `yolo11n-seg.pt`, `yolo11n-pose.pt`, `yolo11n-obb.pt`, `yolo11n-cls.pt`, `yolo11s.pt`, atau file `.pt` eksternal via `Browse…`.
  - Pengguna wajib menekan **Load** terlebih dahulu agar aplikasi memuat model di background (`loadYoloModel`), membaca properti `task` dan `names`, lalu membangun checklist kelas.

- **Dukungan Task & Konversi Output**:
  1. `detect`: Mengambil `result.boxes.xyxy` → `shape_type: "rectangle"`.
  2. `segment`: Mengambil `result.masks.xy` (minimal 3 titik) → `shape_type: "polygon"`.
  3. `pose`: Mengambil `result.keypoints.xy` (`[N, 17, 2]`) dan `keypoints.conf` (`> 0.0`). Setiap titik menghasilkan `shape_type: "point"` dengan label `{nama_kelas}_{COCO_KEYPOINTS[j]}` (17 nama keypoint COCO standar dari `nose` hingga `right_ankle`) dan `group_id = person_index` untuk mengelompokkan kerangka tiap individu.
  4. `obb`: Mengambil `result.obb.xyxyxyxy` (`[N, 4, 2]`) → `shape_type: "oriented_rectangle"`.
  5. `classify`: Ditampilkan peringatan di UI bahwa model klasifikasi level-gambar tidak didukung (tidak menghasilkan koordinat spasial).

- **Parameter UI & Preset Performa**:
  - **Confidence (`conf`)**: `0.25` (default), **IoU (`iou`)**: `0.45` (default).
  - **Images (`scope`)**: `Current image`, `Selected images`, `Unannotated images (N)`, `All project images`.
  - **Performance (`PerformancePreset`)**:
    - `Standard`: `imgsz=640`, `max_det=300`.
    - `Low-spec`: `imgsz=416` (`LOW_SPEC_IMGSZ`, kelipatan stride 32 dengan ~42% jumlah piksel dari 640), `max_det=100` (`LOW_SPEC_MAX_DET`), pembatasan thread CPU, dan `service.unload()` setelah selesai.
  - Mendukung pencatatan per-gambar (`engine_done` dengan key `yolo:<model_filename>`) dan fitur **Resume** lewat `engine_runs`.

---

### 3.6 Mode 6: Keypoints (Localization + DINOv2 / Centroid Transfer)

**Tujuan**: Pipeline dua tahap untuk mendeteksi atau menggunakan objek yang sudah ada, lalu mentransfer keypoint secara *zero-shot* / *few-shot* dari gambar referensi menggunakan DINOv2 dan/atau menghitung centroid geometris objek.

- **File Terkait**:
  - UI Tab: `annotation_engine/ui/dialogs/auto_annotate/keypoints_tab.py`
  - Services:
    - `annotation_engine/services/dinov2.py` (`DINOv2KeypointService`)
    - `annotation_engine/services/keypoint_references.py`
    - `annotation_engine/services/yoloe_service.py`
  - Orkestrasi: `annotation_engine/ui/main_window_mixins/auto_annotate.py` (`runKeypoints`, `_applyKeypointResult`)

- **Model**:
  - Lokalisator (opsional): Checkpoint YOLO-E (`.pt`).
  - Matcher Keypoint: `facebook/dinov2-small` (`DINOV2_IMAGE_SIZE = 518`, `patch_size = 14`, grid fitur `37 × 37`).

- **Tahap 0 — Persiapan Referensi (`keypoint_references.py`)**:
  - `assign_keypoints_to_objects()` memasangkan setiap shape titik (`point`/`keypoint`) ke shape objek (`rectangle`, `polygon`, `circle`, `ellipse`, `linestrip`) berdasarkan prioritas:
    1. `group_id` yang cocok.
    2. Titik berada di dalam poligon objek (`cv2.pointPolygonTest >= 0`, memilih poligon berluas terkecil jika bersarang).
    3. Titik berada di dalam bounding box objek.
    4. Objek terdekat dalam toleransi `max(8.0 px, 0.10 * max(width, height))`.
  - Tombol **Annotate…** menutup dialog, membuka gambar referensi di canvas dengan tool `bbox`, dan setelah pengguna menekan `Ctrl+S`, otomatis membuka kembali tab Keypoints dengan gambar tersebut sudah tercentang.
  - Pada scope `All project images` dan `Selected images`, gambar yang dipilih sebagai referensi **otomatis dikecualikan** (`exclude_references`) agar tidak menduplikasi anotasi dirinya sendiri (gunakan `Current image` jika tetap ingin mengujinya).

- **Tahap 1 — Lokalisasi Objek (`localizer`)**:
  - **`text` (`YOLO-E text prompts`)**: Mempersiapkan text prompt YOLO-E (0–20% progress), lalu mendeteksi polygon objek di setiap gambar target (20–50% progress).
  - **`visual` (`YOLO-E visual reference`)**: Menggunakan bbox dari objek pada referensi yang dicentang untuk encoding SAVPE YOLO-E (0–20% progress), lalu mendeteksi polygon objek di gambar target (20–50% progress).
  - **`existing` (`Already-drawn objects`)**: Tidak menjalankan detektor sama sekali (0–10% progress). Hanya membaca objek yang sudah ada pada gambar target; jika tidak ada gambar target yang memiliki objek, run dibatalkan dengan pesan diagnostik.
  - Hasil deteksi YOLO-E disaring dari duplikat mask bertumpuk oleh `_dedupeObjectShapes()` (menghapus deteksi berlabel sama dengan bbox IoU `>= 0.8`).

- **Tahap 2 — Ekstraksi Keypoint (`method`)**:
  Untuk setiap objek pada gambar target (progress `stage_two_start` – `100%`):

  1. **Alur `centroid` (atau `both`)**:
     - Menghitung titik pusat area poligon via `polygon_centroid()` (`cv2.moments`: `m10/m00`, `m01/m00`, fallback ke rata-rata titik sudut).
     - Membuat shape `point` dengan label `centroid_label` (default `"centroid"`) dan `group_id` milik objek tersebut.

  2. **Alur `dinov2` (atau `both`) — `DINOv2KeypointService.match_in_object()`**:
     - **Pemilihan Kandidat Referensi**: Mengambil objek referensi yang labelnya cocok (case-insensitive) dengan objek target. Jika tidak ada yang cocok, peminjaman lintas-label diizinkan **hanya jika** seluruh objek referensi di daftar yang dicentang hanya memiliki 1 kelas unik (`len(reference_labels) == 1`).
     - **Crop & Masking (`_crop_object` + `_prepare_tensor`)**:
       - Baik objek target maupun setiap objek referensi di-crop berdasarkan bounding box poligon ditambah `margin` piksel (default `4 px`, rentang `0–80 px`).
       - Crop di-resize ke `518 × 518` (bilinear). Piksel di luar poligon objek di-black-out (`0.0`) lalu dinormalisasi dengan mean/std ImageNet.
     - **Ekstraksi Fitur & Cosine Similarity (`_patch_tokens`)**:
       - Tensor dilewatkan ke DINOv2 untuk mengambil patch tokens (`outputs.last_hidden_state[0, 1:, :]`), membentuk grid `37 × 37`.
       - Untuk setiap keypoint pada referensi, indeks patch `(patch_y, patch_x)` dihitung dan vektor fiturnya dinormalisasi L2.
       - Dihitung cosine similarity terhadap seluruh patch target yang berada di dalam mask (`~target_mask_grid` diisi `-1e4`).
       - Peta similarity `37 × 37` di-upsample bilinear ke `518 × 518` dan kembali dimasking di luar poligon target.
       - Untuk multiple reference (*few-shot*), similarity map per label dikumpulkan dan dirata-ratakan (`torch.stack(maps).mean(dim=0)`).
     - **Refinement Sub-Piksel (`_subpixel_at`)**:
       - Dari puncak integer `(x, y)` pada peta `518 × 518`, dilakukan interpolasi kuadratik 1D di sepanjang sumbu X dan Y menggunakan nilai tetangga kiri/kanan dan atas/bawah (`0.5 * (left - right) / (left - 2*centre + right)`, di-clamp ke `[-1, 1]`), lalu dipetakan kembali ke koordinat piksel gambar asli.
     - **Penanganan Mirrored Keypoint Pairs (`Assign left/right keypoints by side`)**:
       - DINOv2 tidak membedakan simetri kiri dan kanan (mis. `left_eye` vs `right_eye`), sehingga argmax tunggal per label bisa memilih sisi yang salah atau menumpuk di satu titik.
       - `detect_keypoint_pairs()` otomatis mengenali pasangan label yang identik kecuali token sisi (`left`/`l`/`lt` vs `right`/`r`/`rt`).
       - Pada setiap referensi, peta similarity kedua label digabung dengan `torch.maximum(left_map, right_map)` lalu dirata-ratakan lintas referensi.
       - `_top_peaks()` mencari hingga 2 puncak tertinggi dengan radius supresi NMS `separation * 0.45` (`PAIR_SUPPRESS_FACTOR`), di mana `separation` adalah jarak rata-rata antar kedua keypoint pada referensi (atau `0.15 * 518` jika tidak diketahui).
       - Jika hanya ada 1 puncak di atas threshold, atau jarak 2 puncak `< separation * 0.55` (`PAIR_COLLAPSE_FACTOR`), dianggap *collapsed* dan hanya 1 titik terkuat yang dipertahankan.
       - Penentuan label kiri/kanan dilakukan secara geometris: `object_axes()` menghitung sumbu utama (*major*) dan sumbu tegak lurus (*side*, mengarah ke kanan) melalui eigen-decomposition kovarians poligon objek. Konvensi sisi positif/negatif dipelajari dari mayoritas referensi (`left_positive` vs `right_positive`), lalu dua puncak pada target diberi label sesuai nilai proyeksinya pada sumbu `side`.
     - **Filter Akhir**: Keypoint hanya disimpan jika `score >= similarity_threshold` (default `0.35`) dan jumlah vote `>= min(consensus_votes, len(candidates))` (default `consensus_votes = 1`).

- **Tahap 3 — Pengelompokan, Deduplikasi, & Navigasi (`_applyKeypointResult`)**:
  - Setiap objek dan keypoint yang dihasilkan dihubungkan melalui `group_id` yang seragam (`next_group_id`). Pada mode `existing`, objek lama yang belum punya `group_id` diperbarui di tempat (`updates`).
  - Deduplikasi point (`_hasEquivalentPoint`): titik dengan label sama dalam radius `<= 2.0 px` tidak ditambahkan ulang.
  - Deduplikasi objek (`_hasEquivalentObject`): objek berlabel sama dengan selisih bounds `<= 2.0 px` atau bbox IoU `>= 0.9` tidak ditambahkan ulang.
  - Jika ada hasil yang tertulis, dialog otomatis ditutup (`dialog.accept()`) dan jika gambar yang sedang aktif tidak ikut berubah, tampilan otomatis berpindah (`loadImage`) ke gambar pertama yang mendapat anotasi baru agar pengguna langsung melihat hasilnya. Jika tidak ada satupun hasil tertulis, dialog tetap terbuka dan menampilkan `_keypointDiagnostics()` berisi panduan penyesuaian parameter.

---

### 3.7 Mode Terkait di Toolbar: Auto-Segment (Live Mode)

Selain 6 mode batch di dalam dialog `Auto Annotate`, terdapat mode interaktif langsung di toolbar utama:

- **File Terkait**:
  - Toolbar: `annotation_engine/ui/widgets/toolbar.py` (`auto_segment_action`)
  - Trigger Canvas: `annotation_engine/ui/main_window_mixins/labels.py` (`onShapeCreated`)
  - Eksekusi: `annotation_engine/ui/main_window_mixins/auto_annotate.py` (`onAutoSegmentToggled`, `_maybeAutoSegment`, `_applyAutoSegmentResult`)

- **Cara Kerja**:
  1. Status toggle disimpan persisten di `QSettings` pada key `"annotation/auto_segment"`.
  2. Ketika aktif dan pengguna menggambar shape baru bertipe `rectangle` (`onShapeCreated`), `_maybeAutoSegment()` memeriksa ketersediaan `mobile_sam.pt` (menawarkan unduhan jika belum ada).
  3. Aplikasi mengambil *snapshot* posisi titik kotak (`label` + `points`), lalu menjalankan `MobileSAMService.segment_polygons()` pada `device='auto'` di background thread.
  4. Setelah selesai, `_locateShape()` mencari kembali kotak yang sesuai snapshot tersebut (toleransi `2.0 px`, mengambil kecocokan terbaru). Jika pengguna sudah menghapus, mengedit, atau meng-undo kotak tersebut selama inferensi berjalan, hasil mask dibuang dengan aman.
  5. Jika kotak masih ada dan mask valid ditemukan, `rectangle` tersebut diganti di tempat (`canvas.applyShapes`) menjadi `shape_type: "polygon"`, dalam **1 langkah undo (`Ctrl+Z`)** sehingga pengguna bisa kembali ke bentuk kotak kapan saja.

---

## 4. Matriks Perbandingan Mode

| Mode | Model / Mesin Utama | Input Prompt | Output Shape | Mendukung `low_spec` | Mendukung Resume (`engine_runs`) | Catatan Kunci |
| :--- | :--- | :--- | :--- | :---: | :---: | :--- |
| **Grounding DINO** | `IDEA-Research/grounding-dino-tiny` | Teks (comma-separated) | `rectangle` | Ya (384/640, CPU) | Ya (`grounding_dino`) | 1 forward pass untuk semua prompt sekaligus |
| **Prompt OBB** | Grounding DINO + MobileSAM + OpenCV | Teks (comma-separated) | `oriented_rectangle` (fallback `rectangle`) | Tidak (ikut device) | Tidak | `points[0]->points[1]` dikanonisasi ke sumbu terpanjang |
| **YOLO-E** | Ultralytics `YOLOE` + MobileCLIP / SAVPE | Teks atau Visual Reference (bbox) | `polygon` atau `rectangle` | Tidak (ikut device) | Tidak | Visual mode mendukung *few-shot* averaging VPE |
| **MobileSAM** | Ultralytics `SAM` (`mobile_sam.pt`) | `rectangle` yang sudah ada | `polygon` | Tidak (ikut device) | Tidak | Opsi hapus kotak sumber; deduplikasi bounds `2 px` |
| **YOLO** | Ultralytics `YOLO` (`.pt` lokal/preset) | Label kelas dari checkpoint | `rectangle`, `polygon`, `point` (pose), `oriented_rectangle` | Ya (416 px, max 100 det) | Ya (`yolo:<model>`) | `classify` ditolak; `pose` memakai 17 COCO keypoints |
| **Keypoints** | (YOLO-E / Existing) + `facebook/dinov2-small` / Centroid | Referensi beranotasi (+ teks / visual / existing) | `point` (+ `polygon` jika pakai YOLO-E) | Tidak (ikut device) | Tidak | Mendukung mirror-pair (`left`/`right`), sub-pixel & consensus |
| **Auto-Segment** | Ultralytics `SAM` (`mobile_sam.pt`) | Kotak baru yang digambar di canvas | Mengubah `rectangle` → `polygon` | Tidak (`auto`) | N/A (interaktif) | Undoable 1 langkah (`Ctrl+Z`) |

---

## 5. Referensi Berkas Kode Sumber

- **Dialog & Tab UI**:
  - [dialog.py](file:///home/nauval/Documents/Annotation_Engine/annotation_engine/ui/dialogs/auto_annotate/dialog.py)
  - [common.py](file:///home/nauval/Documents/Annotation_Engine/annotation_engine/ui/dialogs/auto_annotate/common.py)
  - [performance.py](file:///home/nauval/Documents/Annotation_Engine/annotation_engine/ui/dialogs/auto_annotate/performance.py)
  - [grounding_dino_tab.py](file:///home/nauval/Documents/Annotation_Engine/annotation_engine/ui/dialogs/auto_annotate/grounding_dino_tab.py)
  - [prompt_obb_tab.py](file:///home/nauval/Documents/Annotation_Engine/annotation_engine/ui/dialogs/auto_annotate/prompt_obb_tab.py)
  - [yoloe_tab.py](file:///home/nauval/Documents/Annotation_Engine/annotation_engine/ui/dialogs/auto_annotate/yoloe_tab.py)
  - [mobile_sam_tab.py](file:///home/nauval/Documents/Annotation_Engine/annotation_engine/ui/dialogs/auto_annotate/mobile_sam_tab.py)
  - [yolo_tab.py](file:///home/nauval/Documents/Annotation_Engine/annotation_engine/ui/dialogs/auto_annotate/yolo_tab.py)
  - [keypoints_tab.py](file:///home/nauval/Documents/Annotation_Engine/annotation_engine/ui/dialogs/auto_annotate/keypoints_tab.py)
- **Orkestrasi MainWindow & Job Queue**:
  - [auto_annotate.py](file:///home/nauval/Documents/Annotation_Engine/annotation_engine/ui/main_window_mixins/auto_annotate.py)
  - [jobs.py](file:///home/nauval/Documents/Annotation_Engine/annotation_engine/ui/main_window_mixins/jobs.py)
  - [labels.py](file:///home/nauval/Documents/Annotation_Engine/annotation_engine/ui/main_window_mixins/labels.py)
  - [persistence.py](file:///home/nauval/Documents/Annotation_Engine/annotation_engine/ui/main_window_mixins/persistence.py)
  - [ssh.py](file:///home/nauval/Documents/Annotation_Engine/annotation_engine/ui/main_window_mixins/ssh.py)
  - [job_queue.py](file:///home/nauval/Documents/Annotation_Engine/annotation_engine/services/job_queue.py)
  - [database.py](file:///home/nauval/Documents/Annotation_Engine/annotation_engine/core/database.py)
- **Layanan Inferensi & Helper**:
  - [grounding_dino.py](file:///home/nauval/Documents/Annotation_Engine/annotation_engine/services/grounding_dino.py)
  - [obb_refine.py](file:///home/nauval/Documents/Annotation_Engine/annotation_engine/services/obb_refine.py)
  - [yoloe_service.py](file:///home/nauval/Documents/Annotation_Engine/annotation_engine/services/yoloe_service.py)
  - [mobile_sam.py](file:///home/nauval/Documents/Annotation_Engine/annotation_engine/services/mobile_sam.py)
  - [yolo_service.py](file:///home/nauval/Documents/Annotation_Engine/annotation_engine/services/yolo_service.py)
  - [dinov2.py](file:///home/nauval/Documents/Annotation_Engine/annotation_engine/services/dinov2.py)
  - [keypoint_references.py](file:///home/nauval/Documents/Annotation_Engine/annotation_engine/services/keypoint_references.py)
  - [device.py](file:///home/nauval/Documents/Annotation_Engine/annotation_engine/services/device.py)
  - [model_manager.py](file:///home/nauval/Documents/Annotation_Engine/annotation_engine/services/model_manager.py)
  - [config.py](file:///home/nauval/Documents/Annotation_Engine/annotation_engine/config.py)
