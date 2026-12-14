here is our improvement plan from before

Here's a prioritized set of concrete improvements I found in the codebase, grounded in what's actually there (I inspected the hot paths). The app has grown a lot — notably main_window.py is now ~4,846 lines, and there's DB-backup/image-cache plumbing, YOLOE, OBB refine, etc.
A. Performance (highest impact)
1. Undo snapshots during drag (the big one). canvas._onShapeMoved → _recordHistory() → _snapshot() deep-copies the entire shape list and re-snapshots, on every shape_moved signal — which fires continuously while you drag a shape. On images with many shapes that's O(N) copies per mouse-move → janky dragging, and Ctrl+Z steps one pixel at a time. Fix: snapshot once on drag start and once on release (coalesce), giving smooth drags + a single undo step. High value, low risk.
2. Thumbnails still generated synchronously on first paint for local/DB images (getThumbnail does QPixmap + SmoothTransformation on the UI thread). The SSH path already got a background prefetcher; extend a variant of it to local/DB images (or generate thumbnails from read_image_bytes in a worker) so first-scroll doesn't stall.
3. get_project() called per tile in getThumbnail (a DB round-trip on every paint). Cache the project row/base-path in the grid model.
4. Unbounded thumbnail/overlay caches — thumbnails/overlays dicts grow for the whole session. Add an LRU cap and evict on project switch.
B. Robustness & correctness (cheap, do now)
5. SQLite under concurrent writers — with background workers (prefetch dimension backfill, export, autosave) writing simultaneously, enable PRAGMA journal_mode=WAL + busy_timeout to avoid "database is locked". Very low effort.
6. print() instead of logging — canvas.py (load/append/apply-shape errors) and export_service.py (print("YOLO export error…")) bypass the log file. Switch to the module logger so failures are actually recorded.
C. Code quality / maintainability
7. Break up main_window.py (4.8k lines). Extract cohesive concerns into mixins/services: SSH lifecycle, auto-annotate orchestration, export, navigation, label persistence. Incremental, test-guarded.
8. auto_annotate.py (2.2k lines) — split the per-tab widgets (GDINO/MobileSAM/YOLO/DINOv2) into their own files.
D. Features (in value order)
 9. Persistent thumbnail cache on disk — thumbnails currently regenerate every session. Cache by image id + mtime so reopening a large project is instant (especially nice with DB-backed images).
10. Background local export — local exportDataset still runs synchronously (freezing on big sets); we already backgrounded the SSH export, so reuse that job pattern for local too.
11. Filter by label in the left sidebar — extend the existing annotation-state filter with "has label X / duplicate X" driven by the same per-label breakdown already in the label list.
12. Grid multi-select actions — the grid already supports multi-select for auto-annotate; add "reassign split" and "delete selected images".
13. Settings additions — thumbnail size, default split, backup cadence (ties into backup_sync).
I'd suggest starting with #1 (drag coalescing) + #5 (WAL) + #6 (logging) as a low-risk perf/robustness batch, then #2/#9 for thumbnail performance, and #7 as a longer refactor.
Which of these would you like me to turn into a detailed implementation plan first? (I'm in Plan mode, so I haven't changed anything.)

since we already done section A, B, C, its time to write the detailed implementation plan outline for section D, features