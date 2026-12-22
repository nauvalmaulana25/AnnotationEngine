"""Running and applying the auto-annotation models."""

import logging
import math
import os
from contextlib import nullcontext
from typing import Optional, List, Mapping
from PySide6.QtWidgets import QMessageBox
from PySide6.QtCore import QSettings
from annotation_engine.core.database import (
    get_project_images, get_image, update_image, save_annotation,
    get_annotation, get_setting, get_project_labels, get_project_annotations,
    unannotated_image_ids, engine_done_ids, upsert_engine_done,
    clear_engine_done,
    create_engine_run, get_resumable_engine_run, update_engine_run,
    complete_engine_run,
)
from annotation_engine.ui.dialogs.auto_annotate import AutoAnnotateDialog
from annotation_engine.ui.dialogs.convert_to_bbox import (
    CONVERT_SCOPE_SHAPES, ConvertToBBoxDialog,
)
from annotation_engine.ui.canvas import AnnotationCanvas
from annotation_engine.utils.file_ops import build_labelme_payload
from annotation_engine.services.mobile_sam import MobileSAMService
from annotation_engine.services.yolo_service import (
    YOLOService, yolo_engine_key,
)
from annotation_engine.services.yoloe_service import YOLOEService
from annotation_engine.services.keypoint_references import (
    build_reference, is_object_shape, list_reference_candidates,
    materialise_reference, next_group_id, objects_with_keypoints,
    polygon_centroid, shape_bbox, shape_polygon, visual_prompt_specs,
)
from annotation_engine.services.grounding_dino import LocalGroundingDINOService
from annotation_engine.services.obb_refine import (
    fallback_rectangle_shape, oriented_shape,
)
from annotation_engine.services.model_manager import (
    download_mobile_sam, download_yolo_model, ensure_yoloe_text_encoder,
    mobile_sam_status,
)
from annotation_engine.services.device import (
    DEVICE_CPU, gui_idle_thread_count, inference_threads, is_low_spec,
    is_remote_device, maybe_collect_memory,
)
from annotation_engine.services.remote_inference import (
    MAX_BATCH_SIZE as REMOTE_BATCH_SIZE,
    REMOTE_BATCH_SIZE_SETTING_KEY, REMOTE_FAST_SIZE_SETTING_KEY,
    REMOTE_FP16_SETTING_KEY, REMOTE_MAX_IN_FLIGHT_SETTING_KEY,
    REMOTE_PREFETCH_SETTING_KEY,
    REMOTE_TOKEN_SETTING_KEY, REMOTE_URL_SETTING_KEY, ImagePrefetcher,
    RemoteAuthError, RemoteConfig, RemoteConfigError,
    RemoteGroundingDINOService, RemoteImageError, RemoteInferenceError,
    RemoteMobileSAMService, RemotePromptObbService, RemoteYOLOEService,
    normalize_server_url, prepare_image,
)

logger = logging.getLogger(__name__)

# Timing fields recorded per remote image (all milliseconds).
_REMOTE_TIMING_FIELDS = (
    "encode_ms", "http_ms", "server_inference_ms", "transfer_ms",
    "rescale_ms", "total_ms",
)


def _newRemoteTelemetry() -> dict:
    """Create an empty per-job remote timing aggregate."""
    telemetry = {"images": 0, "successful": 0, "failed": 0}
    for field in _REMOTE_TIMING_FIELDS:
        telemetry[field] = 0.0
    return telemetry


def _recordRemoteOutcome(telemetry, *, ok: bool, timing=None) -> None:
    """Fold one remote image outcome (and its timing, if any) into totals."""
    if telemetry is None:
        return
    telemetry["images"] += 1
    if ok:
        telemetry["successful"] += 1
    else:
        telemetry["failed"] += 1
    if not isinstance(timing, dict):
        return
    for field in _REMOTE_TIMING_FIELDS:
        try:
            value = float(timing.get(field, 0.0))
        except (TypeError, ValueError):
            continue
        if math.isfinite(value) and value > 0:
            telemetry[field] += value


def _remoteTimingSummary(telemetry) -> str:
    """Short human-readable per-job summary; empty when nothing ran."""
    if not isinstance(telemetry, dict) or not telemetry.get("images"):
        return ""
    images = int(telemetry.get("images") or 0)
    successful = int(telemetry.get("successful") or 0)
    failed = int(telemetry.get("failed") or 0)
    count = max(1, successful)

    def avg_seconds(field: str) -> float:
        try:
            return float(telemetry.get(field) or 0.0) / count / 1000.0
        except (TypeError, ValueError):
            return 0.0

    return (
        f"remote {successful}/{images} ok, {failed} failed; "
        f"avg/img total {avg_seconds('total_ms'):.2f}s "
        f"(server {avg_seconds('server_inference_ms'):.2f}s, "
        f"network {avg_seconds('transfer_ms'):.2f}s, "
        f"encode {avg_seconds('encode_ms'):.2f}s, "
        f"rescale {avg_seconds('rescale_ms'):.2f}s)"
    )


def _build_remote_prefetcher(remote_config, resolved):
    """Create a prefetcher only when configured and allowed; else ``None``."""
    if remote_config is None:
        return None
    try:
        count = int(remote_config.prefetch)
    except (TypeError, ValueError):
        count = 2
    if count <= 0:
        return None
    return ImagePrefetcher(
        [task["image_path"] for task in resolved],
        max_side=remote_config.max_image_side,
        max_prefetch=count,
    )


def _take_remote_image(prefetcher, task, remote_config):
    """Return the next encoded image, preparing inline when prefetch is off."""
    if prefetcher is not None:
        return prefetcher.take()
    return prepare_image(
        task["image_path"], max_side=remote_config.max_image_side,
    )


class AutoAnnotateMixin:

    def _appendRemoteTimingToStatus(self, result: dict, timeout: int = 10000):
        """Append the remote timing summary to the current status message."""
        note = _remoteTimingSummary((result or {}).get("remote_timing"))
        if not note or getattr(self, "status_bar", None) is None:
            return
        current = self.status_bar.currentMessage() or ""
        self.status_bar.showMessage(
            f"{current}; {note}" if current else note, timeout,
        )

    # Auto-annotate
    def showAutoAnnotate(
        self, checked=False, *, initial_tab=None, reference_image_id=None
    ):
        if not self.current_project_id:
            QMessageBox.warning(self, "No Project", "Please open a project first.")
            return

        # Pending canvas edits must reach the DB before the dialog computes
        # its per-scope counts.
        self._flushAutosave()
        
        selected_images = self.sidebar.getSelectedImageIds()

        references = list_reference_candidates(self.current_project_id)
        annotations = get_project_annotations(self.current_project_id)

        dialog = AutoAnnotateDialog(
            self,
            self.current_project_id,
            selected_images,
            labels=self._autoAnnotateLabels(),
            annotated_count=len(annotations),
            reference_candidates=references,
            initial_tab=initial_tab,
            reference_image_id=reference_image_id,
        )
        dialog.runMobileSAM.connect(self.runMobileSam)
        dialog.downloadMobileSAM.connect(self.downloadMobileSamModel)
        dialog.runYolo.connect(self.runYolo)
        dialog.loadYoloModel.connect(self.loadYoloModel)
        dialog.downloadYoloModel.connect(self.downloadYoloModel)
        dialog.runYoloe.connect(self.runYoloe)
        dialog.downloadYoloeModel.connect(self.downloadYoloeModel)
        dialog.downloadYoloeTextEncoder.connect(self.downloadYoloeTextEncoder)
        dialog.runGroundingDINO.connect(self.runGroundingDINO)
        dialog.runPromptObb.connect(self.runPromptObb)
        dialog.runKeypoints.connect(self.runKeypoints)
        dialog.annotateReference.connect(self._requestReferenceAnnotation)
        self._auto_annotate_dialog = dialog
        self._pending_reference_image_id = None
        try:
            dialog.exec()
        finally:
            self._auto_annotate_dialog = None

        if self._pending_reference_image_id is not None:
            image_id = self._pending_reference_image_id
            self._pending_reference_image_id = None
            self._startReferenceAnnotation(image_id)

    def _requestReferenceAnnotation(self, image_id: int):
        """Close the dialog so the selected image can be annotated."""
        self._pending_reference_image_id = int(image_id)
        dialog = self._auto_annotate_dialog
        if dialog is not None:
            dialog.reject()

    def _startReferenceAnnotation(self, image_id: int):
        """Open a reference image with the normal drawing tools."""
        self.loadImage(int(image_id))
        self.setTool("bbox")
        self._reference_return_image_id = int(image_id)
        self.status_bar.showMessage(
            "Draw the reference object and its keypoints, then press Ctrl+S "
            "to return to Auto Annotate.",
            15000,
        )

    def _autoAnnotateLabels(self) -> List[str]:
        """Labels offered to the auto-annotate dialogs, in sidebar order."""
        labels = list(self.label_list.getLabels()) if self.label_list else []
        if labels or not self.current_project_id:
            return labels
        return [row['name'] for row in get_project_labels(self.current_project_id)]

    # ------------------------------------------------------------------
    # Remote GPU configuration
    # ------------------------------------------------------------------
    def _remoteTokenFromSettings(self) -> str:
        """Decrypt the saved bearer token, or return an empty string."""
        raw = QSettings().value(REMOTE_TOKEN_SETTING_KEY, "")
        if not raw:
            return ""
        try:
            encryption = getattr(self, "encryption", None)
            if encryption is None:
                from annotation_engine.utils.encryption import EncryptionManager

                encryption = EncryptionManager()
            return encryption.decrypt(str(raw))
        except Exception:
            logger.warning("Could not decrypt remote API token", exc_info=True)
            return ""

    def _remoteInferenceConfig(self, options: Optional[dict] = None) -> RemoteConfig:
        """Build connection and performance settings from options/QSettings."""
        options = options or {}
        url = options.get("remote_url")
        if url is None:
            url = QSettings().value(REMOTE_URL_SETTING_KEY, "")
        token = options.get("remote_token")
        if token is None:
            token = self._remoteTokenFromSettings()

        settings = QSettings()

        def pick_int(option_key, setting_key, default, low, high):
            raw = options.get(option_key)
            if raw is None:
                raw = settings.value(setting_key, default)
            try:
                value = int(raw)
            except (TypeError, ValueError):
                value = default
            return max(low, min(high, value))

        perf = {
            "max_in_flight": pick_int(
                "remote_max_in_flight", REMOTE_MAX_IN_FLIGHT_SETTING_KEY,
                1, 1, 4,
            ),
            "batch_size": pick_int(
                "batch_size", REMOTE_BATCH_SIZE_SETTING_KEY,
                4, 1, 4,
            ),
            "prefetch": pick_int(
                "prefetch", REMOTE_PREFETCH_SETTING_KEY, 2, 0, 4,
            ),
            "max_image_side": pick_int(
                "max_image_side", REMOTE_FAST_SIZE_SETTING_KEY,
                1024, 256, 2048,
            ),
        }
        raw_amp = options.get("use_amp")
        if raw_amp is None:
            raw_amp = settings.value(REMOTE_FP16_SETTING_KEY, "0")
        if isinstance(raw_amp, str):
            use_amp = raw_amp.strip().lower() in ("1", "true", "yes")
        else:
            use_amp = bool(raw_amp)
        return RemoteConfig(
            url=str(url or ""),
            token=str(token or ""),
            use_amp=use_amp,
            **perf,
        )

    def _requireRemoteConfig(
        self, options: Optional[dict] = None,
    ) -> Optional[RemoteConfig]:
        """Validate remote settings before starting a job.

        Shows a warning and returns ``None`` on misconfiguration so callers
        can stop before creating an engine run or spawning a worker.
        """
        try:
            remote_config = self._remoteInferenceConfig(options)
            normalize_server_url(remote_config.url)
            if "\r" in remote_config.token or "\n" in remote_config.token:
                raise RemoteConfigError(
                    "API token must not contain line breaks."
                )
            return remote_config
        except RemoteConfigError as exc:
            QMessageBox.warning(self, "Remote GPU", str(exc))
            return None

    # ------------------------------------------------------------------
    # Auto-annotate image scope
    # ------------------------------------------------------------------
    def _resolveScopeImageIds(
        self,
        scope: str,
        selected_ids=None,
        exclude_ids=(),
        engine: Optional[str] = None,
    ) -> List[int]:
        """Return the image ids an auto-annotate run should touch.

        ``selected_ids`` is the grid selection captured when the dialog
        opened.  Ids outside the current project are ignored, so a stale
        dialog cannot write into another project.  The ``unannotated`` scope
        returns images whose saved annotation has no shapes; ``engine`` is
        kept for call compatibility but no longer affects the scope.
        """
        scope = scope or 'current'
        excluded = {int(i) for i in (exclude_ids or [])}

        if scope == 'all':
            ids = [img['id'] for img in get_project_images(self.current_project_id)]
        elif scope == 'unannotated':
            ids = unannotated_image_ids(self.current_project_id)
        elif scope == 'selected':
            project_ids = {
                img['id'] for img in get_project_images(self.current_project_id)
            }
            ids = [
                int(i) for i in (selected_ids or [])
                if int(i) in project_ids
            ]
        else:
            ids = [self.current_image_id] if self.current_image_id else []

        return [image_id for image_id in ids if image_id not in excluded]

    def _warnEmptyScope(self, scope: str, engine: str):
        """Explain why a scope produced no images to process."""
        if scope == 'selected':
            QMessageBox.warning(
                self, engine, "Select at least one image in the sidebar first."
            )
        elif scope == 'all':
            QMessageBox.warning(self, engine, "This project has no images.")
        elif scope == 'unannotated':
            QMessageBox.warning(
                self, engine, f"This project has no unannotated images for {engine}."
            )
        else:
            QMessageBox.warning(
                self, "No Image", f"Open an image before running {engine}."
            )

    # ------------------------------------------------------------------
    # Worker-side image resolution (shared by every auto-annotate engine)
    # ------------------------------------------------------------------
    def _resolveJobTasks(self, tasks, project_id, progress_callback=None):
        """Attach a readable ``image_path`` to each task on the worker thread.

        Remote (SSH) images are fetched on demand with a dedicated connection,
        so a batch run no longer depends on the grid having scrolled the image
        into view. Tasks whose bytes cannot be read are dropped and their
        filenames returned as ``unavailable``.
        """
        resolver = self._remoteImageResolver(project_id)
        resolved = []
        unavailable = []
        total = len(tasks)
        remote = bool(getattr(resolver, 'remote', False))
        try:
            for index, task in enumerate(tasks):
                filename = task.get('filename') or str(task.get('image_id'))
                if remote and progress_callback is not None:
                    progress_callback(
                        0, f"Preparing {filename} ({index + 1}/{total})…"
                    )
                try:
                    path = resolver(task.get('image'))
                except Exception as exc:
                    logger.warning(
                        "Could not resolve image %s: %s", filename, exc
                    )
                    path = None
                if not path:
                    unavailable.append(filename)
                    continue
                task['image_path'] = path
                resolved.append(task)
        finally:
            close = getattr(resolver, 'close', None)
            if close is not None:
                close()
        return resolved, unavailable

    def _reportUnavailableImages(self, engine: str, result: dict):
        """Append a short skip/failure note to the status bar message."""
        unavailable = list(result.get('unavailable') or [])
        failed = list(result.get('failed') or [])
        if not unavailable and not failed:
            return
        parts = []
        if unavailable:
            parts.append(f"{len(unavailable)} image(s) could not be read")
        if failed:
            parts.append(f"{len(failed)} image(s) failed")
        names = unavailable + failed
        shown = ", ".join(str(name) for name in names[:3])
        if len(names) > 3:
            shown += ", …"
        note = f"{engine}: " + ", ".join(parts) + f" ({shown})"
        current = self.status_bar.currentMessage() if self.status_bar else ""
        self.status_bar.showMessage(
            f"{current}; {note}" if current else note, 10000
        )

    # ------------------------------------------------------------------
    # MobileSAM
    # ------------------------------------------------------------------
    def mobileSamService(
        self, device: str = None, remote_config=None,
    ):
        """Return the shared MobileSAM service, creating it on first use.

        A changed device preference replaces the service, since the device is
        resolved once at construction. Remote adapters are not cached: the
        worker owns one client per job and closes it when finished.
        """
        from annotation_engine.services.device import DEVICE_AUTO

        wanted = device or DEVICE_AUTO
        if is_remote_device(wanted):
            config = remote_config or self._remoteInferenceConfig()
            return RemoteMobileSAMService(config)
        if (
            self._mobile_sam is None
            or getattr(self._mobile_sam, "device_preference", None) != wanted
        ):
            if self._mobile_sam is not None:
                self._mobile_sam.unload()
            self._mobile_sam = MobileSAMService(device=wanted)
        return self._mobile_sam

    def downloadMobileSamModel(self):
        """Download the MobileSAM checkpoint into the models directory."""
        dialog = self._auto_annotate_dialog

        def worker(progress_callback=None):
            return str(download_mobile_sam(progress_callback=progress_callback))

        def on_done(path: str):
            if dialog is not None:
                dialog.refreshModelStatus()
                dialog.setProgress(100, "MobileSAM model ready")
            self.status_bar.showMessage(f"MobileSAM model saved to {path}", 5000)

        def on_error(message: str):
            if dialog is not None:
                dialog.setProgress(0, "Download failed")
            QMessageBox.critical(
                self, "Download Failed",
                f"Could not download the MobileSAM model:\n{message}"
            )

        self._runBackgroundJob(
            'mobile_sam_download', worker, on_done, on_error,
            title="Downloading MobileSAM",
        )

    def runMobileSam(self, options: dict):
        """Segment boxes with MobileSAM, in the background."""
        if not self.current_project_id:
            return
        project_id = self.current_project_id

        label = options.get('label')
        labels = options.get('labels')
        if labels is None:
            # Older callers passed a single label (or the all-labels sentinel).
            labels = [] if label in (None, '', '__all__') else [label]
        labels = [name for name in labels if name]
        source = options.get('source') or 'existing'
        device = options.get('device') or 'auto'
        remove_boxes = bool(options.get('remove_boxes'))
        remote = is_remote_device(device)
        remote_config = None
        if remote:
            remote_config = self._requireRemoteConfig(options)
            if remote_config is None:
                return

        if source == 'existing':
            if not self.current_image_id:
                QMessageBox.warning(
                    self, "No Image", "Open an image before running MobileSAM."
                )
                return
            image_ids = [self.current_image_id]
        elif source == 'selected':
            image_ids = self._resolveScopeImageIds(
                'selected', options.get('image_ids')
            )
            if not image_ids:
                self._warnEmptyScope('selected', "MobileSAM")
                return
        else:
            # "All annotated images" means exactly that. The dialog's selection
            # holds whatever the user clicked to open an image, so it cannot be
            # used to decide the scope.
            image_ids = list(
                get_project_annotations(self.current_project_id).keys()
            )

        # Persist in-flight edits first: the boxes are read from saved data.
        self._flushAutosave()

        tasks = []
        skipped = 0
        for image_id in image_ids:
            image = get_image(image_id)
            if not image:
                continue
            annotation = get_annotation(image_id)
            shapes = annotation['data'].get('shapes', []) if annotation else []
            matched = [
                (index, shape) for index, shape in enumerate(shapes)
                if self._boxMatchesLabels(shape, labels)
            ]
            prompts = []
            for _, shape in matched:
                box = self._shapeBox(shape)
                if box is not None:
                    prompts.append({
                        'box': box,
                        'label': shape.get('label') or 'object',
                        'removable': (shape.get('shape_type') or '') == 'rectangle',
                        'shape': shape,
                    })
            if not prompts:
                skipped += 1
                continue
            tasks.append({
                'image_id': image_id,
                'filename': image.get('filename') or str(image_id),
                'image': image,
                'prompts': prompts,
                'shapes': shapes,
            })

        if not tasks:
            QMessageBox.information(
                self, "MobileSAM",
                "No rectangles matched. Draw bounding boxes first, or tick "
                "the labels you want to segment."
            )
            return

        min_score = float(options.get('iou_threshold') or 0.0)
        # A single ticked label names the output; otherwise each mask keeps the
        # label of the box that prompted it.
        fallback_label = labels[0] if len(labels) == 1 else None

        def worker(progress_callback=None):
            telemetry = _newRemoteTelemetry() if remote else None
            resolved, unavailable = self._resolveJobTasks(
                tasks, project_id, progress_callback
            )
            if not resolved:
                return {
                    'results': {},
                    'label': fallback_label,
                    'tasks': [],
                    'device': '',
                    'skipped_boxes': [],
                    'unavailable': unavailable,
                    'failed': [],
                    'remote_timing': telemetry,
                }
            service = (
                self.mobileSamService(device, remote_config=remote_config)
                if remote else self.mobileSamService(device)
            )
            results = {}
            skipped_boxes = []
            failed = []
            total = len(resolved)
            prefetcher = (
                _build_remote_prefetcher(remote_config, resolved)
                if remote else None
            )
            try:
                if remote:
                    chunk_size = max(1, int(remote_config.batch_size))
                    for start in range(0, len(resolved), chunk_size):
                        chunk = resolved[start:start + chunk_size]
                        chunk_len = len(chunk)

                        def chunk_report(percent, message, _start=start,
                                         _len=chunk_len):
                            overall = int(
                                ((_start + (percent / 100.0) * _len)
                                 / total) * 100
                            )
                            if progress_callback is not None:
                                progress_callback(overall, message)

                        chunk_report(
                            0,
                            f"Running MobileSAM batch ({chunk_len} image(s))…",
                        )
                        items = []
                        tasks_by_id = {}
                        for task in chunk:
                            try:
                                encoded = _take_remote_image(prefetcher, task, remote_config)
                            except InterruptedError:
                                raise
                            except RemoteImageError as exc:
                                logger.warning(
                                    "Could not prepare image %s: %s",
                                    task['filename'], exc,
                                )
                                failed.append(task['filename'])
                                _recordRemoteOutcome(telemetry, ok=False)
                                continue
                            request_id = str(task['image_id'])
                            items.append({
                                'request_id': request_id,
                                'encoded': encoded,
                                'boxes': [
                                    prompt['box']
                                    for prompt in task['prompts']
                                ],
                                'labels': [
                                    prompt['label']
                                    for prompt in task['prompts']
                                ],
                            })
                            tasks_by_id[request_id] = task
                        if not items:
                            continue
                        try:
                            batch_results = service.segment_labeled_batch(
                                items, min_score=min_score,
                                progress_callback=chunk_report,
                            )
                        except (InterruptedError, RemoteInferenceError):
                            raise
                        except Exception as exc:
                            logger.warning(
                                "MobileSAM remote batch failed (%d image(s)): "
                                "%s", len(items), exc,
                            )
                            for task in tasks_by_id.values():
                                failed.append(task['filename'])
                                _recordRemoteOutcome(telemetry, ok=False)
                            continue
                        for task in chunk:
                            request_id = str(task['image_id'])
                            if request_id not in tasks_by_id:
                                continue
                            result = batch_results.get(request_id)
                            if not isinstance(result, Mapping) or (
                                result.get('status') != 'ok'
                            ):
                                error = (
                                    result.get('error')
                                    if isinstance(result, Mapping) else None
                                )
                                logger.warning(
                                    "MobileSAM failed on image %s: %s",
                                    task['filename'],
                                    error or "remote batch error",
                                )
                                failed.append(task['filename'])
                                _recordRemoteOutcome(telemetry, ok=False)
                                continue
                            _recordRemoteOutcome(
                                telemetry, ok=True,
                                timing=result.get('timing'),
                            )
                            results[task['image_id']] = (
                                result.get('entries') or []
                            )
                            for missing in (
                                result.get('skipped_labels') or []
                            ):
                                skipped_boxes.append(
                                    (task['image_id'], missing)
                                )
                else:
                    for index, task in enumerate(resolved):
                        def report(percent, message, _i=index):
                            overall = int(
                                ((_i + (percent / 100)) / total) * 100
                            )
                            if progress_callback is not None:
                                progress_callback(overall, message)

                        # Each mask keeps the label of the box that prompted
                        # it, so an all-labels run still produces per-class
                        # shapes.
                        try:
                            entries = service.segment_labeled(
                                task['image_path'],
                                [prompt['box'] for prompt in task['prompts']],
                                [prompt['label'] for prompt in task['prompts']],
                                report,
                                min_score=min_score,
                            )
                        except (InterruptedError, RemoteAuthError, RemoteConfigError):
                            raise
                        except Exception as exc:
                            logger.warning(
                                "MobileSAM failed on image %s: %s",
                                task['filename'], exc,
                            )
                            failed.append(task['filename'])
                            continue
                        results[task['image_id']] = entries
                        for missing in getattr(service, 'last_skipped_labels', []):
                            skipped_boxes.append((task['image_id'], missing))
            finally:
                if prefetcher is not None:
                    prefetcher.close()
                if remote:
                    service.unload()
            return {
                'results': results,
                'label': fallback_label,
                'tasks': resolved,
                'device': service.device_description,
                'skipped_boxes': skipped_boxes,
                'unavailable': unavailable,
                'failed': failed,
                'remote_timing': telemetry,
            }

        def on_done(result: dict):
            self._applyMobileSamResult(result, remove_boxes=remove_boxes)
            for image_id, missing in result.get('skipped_boxes') or []:
                logger.info(
                    "MobileSAM skipped a box on image %s (label %r): "
                    "no mask above the confidence floor",
                    image_id, missing,
                )
            if skipped:
                self.status_bar.showMessage(
                    f"MobileSAM finished; {skipped} image(s) had no matching boxes",
                    4000,
                )
            self._reportUnavailableImages("MobileSAM", result)
            self._appendRemoteTimingToStatus(result)

        def on_error(message: str):
            QMessageBox.critical(
                self, "MobileSAM Failed", f"Segmentation failed:\n{message}"
            )

        self._mobile_sam_job = self._runBackgroundJob(
            'mobile_sam', worker, on_done, on_error,
            title="Running MobileSAM",
        )

    @staticmethod
    def _shapeBox(shape: dict) -> Optional[List[float]]:
        """Return a shape's bounding box as ``[x1, y1, x2, y2]``."""
        points = shape.get('points') or []
        if not points:
            return None
        xs = [p[0] for p in points if len(p) >= 2]
        ys = [p[1] for p in points if len(p) >= 2]
        if not xs or not ys:
            return None
        return [float(min(xs)), float(min(ys)), float(max(xs)), float(max(ys))]

    @staticmethod
    def _boxMatchesLabels(shape: dict, labels: Optional[List[str]]) -> bool:
        """Whether a shape should prompt MobileSAM for the chosen labels.

        Only rectangles qualify. MobileSAM is box-prompted, and a generated
        polygon must never feed back in as a prompt: doing so re-segments it
        on every run and multiplies the shape count.
        """
        if (shape.get('shape_type') or '') != 'rectangle':
            return False
        if not labels:
            return True
        return (shape.get('label') or '') in set(labels)

    def _applyMobileSamResult(self, result: dict, *, remove_boxes: bool = False):
        """Add the generated polygons to each image, dropping their prompts."""
        results = result.get('results') or {}
        tasks = {task['image_id']: task for task in (result.get('tasks') or [])}
        fallback_label = result.get('label')
        added = 0
        removed = 0
        duplicates = 0
        others_changed = False

        for image_id, entries in results.items():
            if not entries:
                continue
            image = get_image(image_id)
            if not image:
                continue

            task = tasks.get(image_id) or {}
            source_shapes = list(task.get('shapes') or [])
            prompts = task.get('prompts') or []

            # Which prompts actually produced a mask, identified by identity of
            # the box rather than list position, so a concurrent edit cannot
            # make us delete the wrong shape.
            used = set()
            for prompt_index, _label, _polygon in entries:
                if 0 <= prompt_index < len(prompts):
                    used.add(prompt_index)

            if remove_boxes:
                # Only rectangles: a hand-drawn polygon may carry detail the
                # mask does not reproduce.
                doomed = [
                    id(prompts[i]['shape'])
                    for i in used
                    if prompts[i].get('removable')
                ]
                kept = [s for s in source_shapes if id(s) not in doomed]
                removed += len(source_shapes) - len(kept)
                source_shapes = kept

            new_shapes = list(source_shapes)
            skipped_duplicates = 0
            for _index, label, polygon in entries:
                final_label = label or fallback_label or 'object'
                if self._hasEquivalentPolygon(new_shapes, final_label, polygon):
                    # Already segmented: re-adding it would duplicate the shape
                    # every time the user re-runs with boxes kept.
                    skipped_duplicates += 1
                    continue
                new_shapes.append({
                    'label': final_label,
                    'points': polygon,
                    'group_id': None,
                    'description': '',
                    'shape_type': 'polygon',
                    'flags': {},
                    'mask': None,
                })
                added += 1

            duplicates += skipped_duplicates

            if image_id == self.current_image_id:
                # applyShapes keeps the undo history, so both the new masks and
                # the removed prompts can be undone with Ctrl+Z.
                self.canvas.applyShapes(new_shapes)
            else:
                self._saveShapesForImage(image, new_shapes)
                others_changed = True

        if others_changed:
            # Other images were written straight to the database; refresh the
            # grid so their thumbnails stop showing stale annotations.
            self._syncGridAnnotations()

        device = result.get('device')
        suffix = f" on {device}" if device else ""
        skipped_boxes = len(result.get('skipped_boxes') or [])
        if added:
            detail = f"MobileSAM added {added} shape(s){suffix}"
            if removed:
                detail += f", removed {removed} box(es)"
            if duplicates:
                detail += f", skipped {duplicates} already-segmented box(es)"
            if skipped_boxes:
                detail += f"; {skipped_boxes} box(es) had no usable mask"
            self.status_bar.showMessage(detail, 6000)
        elif duplicates:
            self.status_bar.showMessage(
                f"MobileSAM skipped {duplicates} already-segmented box(es)",
                5000,
            )
        else:
            message = "MobileSAM produced no usable masks"
            if skipped_boxes:
                message += f" ({skipped_boxes} box(es) below the confidence floor)"
            self.status_bar.showMessage(message, 5000)

    # Tolerance in pixels when deciding two masks are the same shape.
    POLYGON_MATCH_TOLERANCE = 2.0

    @classmethod
    def _hasEquivalentPolygon(cls, shapes: List[dict], label: str,
                              polygon: List[List[float]]) -> bool:
        """Whether ``shapes`` already holds this polygon under this label.

        MobileSAM is deterministic, so a re-run over the same box reproduces
        the same outline; comparing bounds is enough to spot it. The small
        tolerance absorbs float noise without merging genuinely distinct masks.
        """
        new_bounds = cls._polygonBounds(polygon)
        if new_bounds is None:
            return False
        for shape in shapes:
            if (shape.get('shape_type') or '') != 'polygon':
                continue
            if (shape.get('label') or '') != label:
                continue
            bounds = cls._polygonBounds(shape.get('points') or [])
            if bounds is None:
                continue
            if all(
                abs(a - b) <= cls.POLYGON_MATCH_TOLERANCE
                for a, b in zip(bounds, new_bounds)
            ):
                return True
        return False

    @staticmethod
    def _polygonBounds(points: List) -> Optional[List[float]]:
        """Return ``[min_x, min_y, max_x, max_y]`` for a point list."""
        coords = [
            (float(p[0]), float(p[1]))
            for p in (points or [])
            if len(p) >= 2
        ]
        if not coords:
            return None
        xs = [c[0] for c in coords]
        ys = [c[1] for c in coords]
        return [min(xs), min(ys), max(xs), max(ys)]

    def _saveShapesForImage(self, image: dict, shapes: List[dict]):
        """Persist shapes for an image that is not currently open."""
        width = image.get('width')
        height = image.get('height')
        if not width or not height:
            # Resolvers backfill dimensions in the database, not in an
            # already-built task dict.
            fresh = get_image(image['id'])
            if fresh:
                image = {
                    **image,
                    'width': fresh.get('width'),
                    'height': fresh.get('height'),
                }
                width = image.get('width')
                height = image.get('height')
        payload = build_labelme_payload(
            shapes=shapes,
            image_path=self._labelImagePath(image),
            image_width=width or 0,
            image_height=height or 0,
        )
        save_annotation(image['id'], payload)
        update_image(image['id'], has_annotation=1)
        self._writeLabelFile(image, payload)

    # ------------------------------------------------------------------
    # Auto-Segment and shape utilities
    # ------------------------------------------------------------------
    AUTO_SEGMENT_SETTING_KEY = "annotation/auto_segment"

    def onAutoSegmentToggled(self, enabled: bool):
        """Remember whether new boxes should become segments."""
        QSettings().setValue(
            self.AUTO_SEGMENT_SETTING_KEY, "1" if enabled else "0"
        )
        self.status_bar.showMessage(
            "Auto-Segment on: new boxes become segments"
            if enabled
            else "Auto-Segment off: new boxes stay boxes",
            4000,
        )

    def _maybeAutoSegment(self, shape_data: dict):
        """Segment a freshly drawn box when Auto-Segment is enabled."""
        if not self.current_image_id or self.toolbar is None:
            return
        if not self.toolbar.isAutoSegmentEnabled():
            return
        # Only axis-aligned boxes: a polygon is already a segment and an
        # oriented box has its own shape MobileSAM would flatten.
        if (shape_data.get('shape_type') or '') != 'rectangle':
            return
        box = self._shapeBox(shape_data)
        if box is None or box[2] <= box[0] or box[3] <= box[1]:
            return

        if not mobile_sam_status().get('present'):
            reply = QMessageBox.question(
                self, "Auto-Segment",
                "Auto-Segment needs the MobileSAM model, which is not "
                "downloaded yet.\n\nDownload it now? The box stays as drawn "
                "until the model is ready.",
                QMessageBox.Yes | QMessageBox.Cancel,
            )
            if reply != QMessageBox.Yes:
                self.toolbar.setAutoSegment(False)
                self.onAutoSegmentToggled(False)
                return
            self.downloadMobileSamModel()
            return

        image = get_image(self.current_image_id)
        if not image:
            return
        image_path = self.ensure_local_image(image)
        if not image_path or not os.path.exists(image_path):
            return

        # Everything needed to find this exact shape again: the user may undo,
        # delete it, or switch images while the model runs.
        snapshot = {
            'image_id': int(self.current_image_id),
            'label': shape_data.get('label') or '',
            'points': [
                [float(point[0]), float(point[1])]
                for point in (shape_data.get('points') or [])
                if len(point) >= 2
            ],
        }

        def worker(progress_callback=None):
            service = self.mobileSamService('auto')
            polygons = service.segment_polygons(
                image_path, [box], progress_callback
            )
            return {
                'snapshot': snapshot,
                'polygon': polygons[0] if polygons else None,
                'device': service.device_description,
            }

        def on_done(result: dict):
            self._applyAutoSegmentResult(result)

        def on_error(message: str):
            self.status_bar.showMessage(
                f"Auto-Segment failed; the box was kept ({message})", 6000
            )

        self.status_bar.showMessage(
            f"Segmenting {snapshot['label'] or 'box'}…", 4000
        )
        self._runBackgroundJob(
            'auto_segment', worker, on_done, on_error, title="Auto-Segment",
        )

    @classmethod
    def _locateShape(
        cls, shapes: List[dict], snapshot: dict
    ) -> Optional[int]:
        """Find the shape a snapshot describes, newest match first."""
        label = snapshot.get('label') or ''
        wanted = snapshot.get('points') or []
        tolerance = cls.POLYGON_MATCH_TOLERANCE
        found = None
        for index, shape in enumerate(shapes or []):
            if (shape.get('label') or '') != label:
                continue
            points = shape.get('points') or []
            if len(points) != len(wanted):
                continue
            matches = True
            for point, target in zip(points, wanted):
                if (
                    abs(float(point[0]) - float(target[0])) > tolerance
                    or abs(float(point[1]) - float(target[1])) > tolerance
                ):
                    matches = False
                    break
            if matches:
                # A duplicate drawn later is the one that just triggered the
                # job, so the last match wins.
                found = index
        return found

    def _applyAutoSegmentResult(self, result: dict):
        """Replace the prompting box with the mask's polygon."""
        snapshot = result.get('snapshot') or {}
        polygon = result.get('polygon')
        image_id = snapshot.get('image_id')
        label = snapshot.get('label') or 'box'
        device = result.get('device')
        suffix = f" on {device}" if device else ""

        if not image_id or not polygon:
            self.status_bar.showMessage(
                f"Auto-Segment found no usable mask for {label}; the box "
                "was kept",
                6000,
            )
            return
        if self.canvas is None:
            return

        if image_id == self.current_image_id:
            shapes = self.canvas.getShapesData()
        else:
            annotation = get_annotation(image_id)
            shapes = list(
                ((annotation or {}).get('data') or {}).get('shapes') or []
            )

        index = self._locateShape(shapes, snapshot)
        if index is None:
            # Undone, deleted or edited while the model ran: dropping the
            # stale mask beats overwriting a shape the user has since changed.
            self.status_bar.showMessage(
                f"Auto-Segment result for {label} discarded (the box changed)",
                5000,
            )
            return

        replacement = dict(shapes[index])
        replacement['points'] = polygon
        replacement['shape_type'] = 'polygon'
        replacement['mask'] = None
        new_shapes = list(shapes)
        new_shapes[index] = replacement

        if image_id == self.current_image_id:
            # One undo step puts the box back.
            self.canvas.applyShapes(new_shapes)
        else:
            image = get_image(image_id)
            if not image:
                return
            self._saveShapesForImage(image, new_shapes)
            self._syncGridAnnotations()
        self.status_bar.showMessage(f"Segmented {label}{suffix}", 4000)

    def _refreshConvertToBBoxState(self):
        """Enable Convert to BBox whenever a project is loaded.

        The dialog offers "all images", which needs no selection, so gating the
        action on the current selection would hide a valid scope.
        """
        if self.toolbar is None:
            return
        self.toolbar.setConvertToBBoxEnabled(bool(self.current_project_id))

    def showConvertToBBox(self, checked=False):
        """Ask for a scope, then convert segments to bounding boxes."""
        if not self.current_project_id:
            QMessageBox.warning(
                self, "No Project", "Please open a project first."
            )
            return

        # Pending canvas edits must reach the dialog's counts and the writes.
        self._flushAutosave()

        annotations = get_project_annotations(self.current_project_id)
        if self.current_image_id:
            # The live canvas is the source of truth for the open image; the
            # database copy lags behind the autosave timer.
            annotations[self.current_image_id] = (
                self.canvas.getShapesData() if self.canvas else []
            )

        dialog = ConvertToBBoxDialog(
            self,
            annotations=annotations,
            labels=self._autoAnnotateLabels(),
            current_image_id=self.current_image_id,
            selected_image_ids=self.sidebar.getSelectedImageIds(),
            selected_shapes=self._selectedShapesData(),
            image_count=len(get_project_images(self.current_project_id)),
        )
        if not dialog.exec():
            return
        self._applyConvertToBBox(
            dialog.scope(), set(dialog.selectedLabels()), dialog.imageIds()
        )

    def _selectedShapesData(self) -> List[dict]:
        """Shape dicts for the current canvas selection."""
        if not self.canvas:
            return []
        shapes = self.canvas.getShapesData()
        return [
            shapes[index]
            for index in self.canvas.getSelectedIndices()
            if 0 <= index < len(shapes)
        ]

    def _applyConvertToBBox(
        self, scope: str, labels: set, image_ids: List[int]
    ):
        """Convert the chosen images' segments and persist the result."""
        if not image_ids:
            self.status_bar.showMessage("Nothing to convert", 4000)
            return

        total_converted = 0
        total_skipped = 0
        touched = 0
        current_changed = False
        others_changed = False

        for image_id in image_ids:
            if image_id == self.current_image_id and self.canvas is not None:
                source_shapes = self.canvas.getShapesData()
                # "Selected shapes" restricts the run to those positions; the
                # rest of the image is returned unchanged.
                indices = None
                if scope == CONVERT_SCOPE_SHAPES:
                    indices = set(self.canvas.getSelectedIndices())
                    if not indices:
                        continue
                new_shapes, converted, skipped = (
                    AnnotationCanvas.convertShapeDicts(
                        source_shapes, "rectangle", labels, indices
                    )
                )
                total_skipped += skipped
                if not converted:
                    continue
                # One undo step restores every shape on this image.
                self.canvas.applyShapes(new_shapes)
                current_changed = True
            else:
                image = get_image(image_id)
                if not image:
                    continue
                annotation = get_annotation(image_id)
                shapes = list(
                    ((annotation or {}).get('data') or {}).get('shapes') or []
                )
                new_shapes, converted, skipped = (
                    AnnotationCanvas.convertShapeDicts(
                        shapes, "rectangle", labels
                    )
                )
                total_skipped += skipped
                if not converted:
                    continue
                self._saveShapesForImage(image, new_shapes)
                others_changed = True

            total_converted += converted
            touched += 1

        if others_changed:
            # Other images were written straight to the database.
            self._syncGridAnnotations()

        if total_converted:
            message = (
                f"Converted {total_converted} segment(s) in {touched} image(s)"
            )
            if total_skipped:
                message += (
                    f"; skipped {total_skipped} (points, lines or locked)"
                )
            self.status_bar.showMessage(message, 6000)
        else:
            message = "Nothing to convert"
            if total_skipped:
                message += (
                    f"; {total_skipped} shape(s) cannot become boxes "
                    "(points, lines or locked)"
                )
            self.status_bar.showMessage(message, 6000)

        if current_changed:
            self._afterShapeHistoryChange()
        self._refreshConvertToBBoxState()

    # ------------------------------------------------------------------
    # YOLO
    # ------------------------------------------------------------------
    def yoloService(self, model_path: str, device: str = None) -> YOLOService:
        """Return the YOLO service for a model path + device, cached."""
        from annotation_engine.services.device import DEVICE_AUTO

        wanted = device or DEVICE_AUTO
        if is_remote_device(wanted):
            raise RemoteConfigError(
                "Remote GPU is not supported for custom YOLO yet "
                "(Phase 2); use a local device."
            )
        key = (str(model_path), wanted)
        service = self._yolo_services.get(key)
        if service is None:
            service = YOLOService(model_path, device=wanted)
            self._yolo_services[key] = service
        return service

    def loadYoloModel(self, options: dict):
        """Load a YOLO model in the background and report its task + classes."""
        model_path = options.get('model_path')
        if not model_path:
            return
        device = options.get('device') or 'auto'
        if is_remote_device(device):
            QMessageBox.warning(
                self, "YOLO",
                "Remote GPU is not supported for custom YOLO yet "
                "(Phase 2); choose a local device.",
            )
            return
        if is_low_spec() and not is_remote_device(device):
            # Match the device a low-spec run will use.
            device = DEVICE_CPU
        dialog = self._auto_annotate_dialog

        def worker(progress_callback=None):
            service = self.yoloService(model_path, device)
            return service.load(progress_callback)

        def on_done(info: dict):
            if dialog is not None:
                dialog.setYoloModelInfo(info.get('task'), info.get('names') or {})
                dialog.setYoloRunning(False)
            self.status_bar.showMessage(
                f"YOLO model loaded ({info.get('task')})", 3000
            )

        def on_error(message: str):
            if dialog is not None:
                dialog.setYoloRunning(False)
                dialog.yolo_task_label.setText("Failed to load model")
            QMessageBox.critical(
                self, "YOLO Load Failed", f"Could not load the model:\n{message}"
            )

        if dialog is not None:
            dialog.setYoloRunning(True)
        self._runBackgroundJob(
            'yolo_load', worker, on_done, on_error, title="Loading YOLO model",
        )

    def downloadYoloModel(self, options: dict):
        """Download a preset YOLO checkpoint into the models folder."""
        path = options.get('model_path')
        if not path:
            return
        name = os.path.basename(path)
        dialog = self._auto_annotate_dialog

        def worker(progress_callback=None):
            return str(download_yolo_model(
                name, progress_callback=progress_callback
            ))

        def on_done(saved: str):
            if dialog is not None:
                dialog._refreshYoloModels()
                dialog.setProgress(100, "YOLO checkpoint ready")
            self.status_bar.showMessage(
                f"YOLO model saved to {saved}", 5000
            )

        def on_error(message: str):
            QMessageBox.critical(
                self, "Download Failed",
                f"Could not download the YOLO model:\n{message}",
            )

        if dialog is not None:
            dialog.setYoloRunning(True)
        self._runBackgroundJob(
            'yolo_download', worker, on_done, on_error,
            title=f"Downloading {name}",
        )

    def runYolo(self, options: dict):
        """Run YOLO with per-image write-back and resumable checkpoints.

        The low-spec preset shrinks the input to 416 px and caps detections at
        100, caps CPU threads and releases the model after the run; on a machine
        the hardware profile flags as low-spec the device is forced to CPU.
        Every finished non-open image is written immediately, so an interrupted
        run keeps its progress and can resume from the remaining images.
        """
        if not self.current_project_id:
            return
        project_id = self.current_project_id
        run_engine = "yolo"

        model_path = options.get('model_path')
        if not model_path:
            QMessageBox.warning(self, "YOLO", "Pick a model file first.")
            return
        labels = [name for name in (options.get('labels') or []) if name]
        if not labels:
            QMessageBox.warning(self, "YOLO", "Tick at least one label.")
            return

        conf = float(options.get('conf') or 0.25)
        iou = float(options.get('iou') or 0.45)
        low_spec = bool(options.get('low_spec'))
        device = options.get('device') or 'auto'
        scope = options.get('scope') or 'current'
        resume = bool(options.get('resume'))

        run_id = None
        image_order: List[int] = []
        scope_kind = scope

        if resume:
            run_record = get_resumable_engine_run(project_id, run_engine)
            if run_record:
                run_id = run_record['id']
                config = run_record.get('config') or {}
                model_path = config.get('model_path') or model_path
                labels = [
                    name for name in (config.get('labels') or []) if name
                ]
                conf = float(config.get('conf') or 0.25)
                iou = float(config.get('iou') or 0.45)
                low_spec = bool(config.get('low_spec'))
                device = config.get('device') or 'auto'
                scope_kind = config.get('scope_kind') or 'unannotated'
                image_order = [
                    int(i) for i in run_record.get('image_order') or []
                ]
            else:
                resume = False
        if not model_path or not labels:
            return
        if is_remote_device(device):
            QMessageBox.warning(
                self, "YOLO",
                "Remote GPU is not supported for custom YOLO yet "
                "(Phase 2); choose a local device.",
            )
            return
        if resume and not os.path.isfile(model_path):
            QMessageBox.warning(
                self, "YOLO",
                "The checkpoint used by the interrupted run is missing.\n"
                "Download it again or start over.",
            )
            return

        if is_low_spec() and not is_remote_device(device):
            # Safety: a weak machine stays on CPU regardless of saved settings.
            device = DEVICE_CPU
            low_spec = True

        # Persist pending edits before scope resolution and background writes.
        self._flushAutosave()

        done_key = yolo_engine_key(model_path)

        if resume:
            done = engine_done_ids(project_id, done_key)
            image_ids = [i for i in image_order if i not in done]
        else:
            image_ids = self._resolveScopeImageIds(
                scope, options.get('image_ids'), engine=done_key,
            )
            image_order = list(image_ids)

        if not image_ids:
            if resume and run_id is not None:
                update_engine_run(run_id, 'completed')
                self.status_bar.showMessage(
                    "YOLO: no unannotated images remain.", 5000
                )
                return
            self._warnEmptyScope(scope, "YOLO")
            return

        tasks = []
        for image_id in image_ids:
            image = get_image(image_id)
            if not image:
                continue
            tasks.append({
                'image_id': image_id,
                'filename': image.get('filename') or str(image_id),
                'image': image,
            })
        if not tasks:
            self._warnEmptyScope(scope, "YOLO")
            return

        if run_id is None:
            run_id = create_engine_run(project_id, run_engine, {
                'model_path': model_path,
                'labels': labels,
                'conf': conf,
                'iou': iou,
                'low_spec': low_spec,
                'device': device,
                'scope_kind': scope_kind,
            }, image_order)

        current_ids = set(image_ids)
        open_image_id = (
            self.current_image_id
            if self.current_image_id in current_ids else None
        )

        def worker(progress_callback=None):
            current_shapes = []
            failed: List[str] = []
            unavailable: List[str] = []
            others_changed = False
            total = len(tasks)
            resolver = self._remoteImageResolver(project_id)
            remote = bool(getattr(resolver, 'remote', False))
            try:
                with inference_threads(low_spec):
                    service = self.yoloService(model_path, device)
                    try:
                        if progress_callback is not None:
                            def load_report(percent, message):
                                progress_callback(
                                    int(percent * 0.05), message
                                )
                        else:
                            load_report = None
                        # Fail fast on a missing/broken checkpoint instead of
                        # recording every image as failed.
                        service.load(load_report)
                        for i, task in enumerate(tasks):
                            def report(percent, message, _i=i):
                                overall = int(
                                    ((_i + percent / 100) / total) * 100
                                )
                                if progress_callback is not None:
                                    progress_callback(overall, message)

                            filename = task['filename']
                            if remote:
                                report(
                                    0,
                                    f"Preparing {filename} "
                                    f"({i + 1}/{total})…",
                                )
                            try:
                                path = resolver(task.get('image'))
                            except Exception as exc:
                                logger.warning(
                                    "Could not resolve image %s: %s",
                                    filename, exc,
                                )
                                path = None
                            if not path:
                                unavailable.append(filename)
                                continue

                            try:
                                shapes = service.predict(
                                    path, labels, conf, iou, report,
                                    low_spec=low_spec,
                                )
                            except (InterruptedError, RemoteAuthError, RemoteConfigError):
                                raise
                            except Exception as exc:
                                logger.warning(
                                    "YOLO failed on image %s: %s",
                                    filename, exc,
                                )
                                failed.append(filename)
                                continue

                            image = get_image(task['image_id'])
                            if image is None:
                                continue
                            if task['image_id'] == open_image_id:
                                current_shapes = shapes
                            else:
                                if shapes:
                                    annotation = get_annotation(
                                        task['image_id']
                                    )
                                    existing = (
                                        annotation['data'].get('shapes', [])
                                        if annotation else []
                                    )
                                    self._saveShapesForImage(
                                        image, list(existing) + shapes,
                                    )
                                    others_changed = True
                                upsert_engine_done(
                                    project_id, done_key,
                                    task['image_id'],
                                )
                    finally:
                        if low_spec:
                            service.unload()
            finally:
                close = getattr(resolver, 'close', None)
                if close is not None:
                    close()
            return {
                'run_id': run_id,
                'done_key': done_key,
                'current_shapes': current_shapes,
                'open_image_id': open_image_id,
                'others_changed': others_changed,
                'failed': failed,
                'unavailable': unavailable,
                'low_spec': low_spec,
            }

        def on_done(result: dict):
            done_key = result.get('done_key') or yolo_engine_key(model_path)
            open_id = result.get('open_image_id')
            shapes = result.get('current_shapes') or []
            applied_to_db = False
            if open_id is not None and get_image(open_id) is not None:
                if shapes:
                    if self.current_image_id == open_id:
                        self._applyYoloCurrent(shapes)
                    else:
                        # The user closed the dialog and moved to another
                        # image while the job finished.
                        image = get_image(open_id)
                        annotation = get_annotation(open_id)
                        existing = (
                            annotation['data'].get('shapes', [])
                            if annotation else []
                        )
                        self._saveShapesForImage(
                            image, list(existing) + shapes,
                        )
                        applied_to_db = True
                upsert_engine_done(project_id, done_key, open_id)
            if result.get('others_changed') or applied_to_db:
                self._syncGridAnnotations()
            rid = result.get('run_id')
            if rid is not None:
                complete_engine_run(rid)
            done_count = len(engine_done_ids(project_id, done_key))
            suffix = " (low-spec)" if result.get('low_spec') else ""
            self.status_bar.showMessage(
                f"YOLO: {done_count} image(s) annotated{suffix}", 8000
            )
            self._reportUnavailableImages("YOLO", result)
            dialog = self._auto_annotate_dialog
            if dialog is not None and hasattr(dialog, "updateScopeCounts"):
                dialog.updateScopeCounts()

        def on_error(message: str):
            if self.current_project_id == project_id:
                self._syncGridAnnotations()
            dialog = self._auto_annotate_dialog
            if dialog is not None and hasattr(dialog, "updateScopeCounts"):
                dialog.updateScopeCounts()
            if message == "Job cancelled":
                self.status_bar.showMessage(
                    "YOLO interrupted — progress saved; resume from the "
                    "dialog.",
                    10000,
                )
                return
            QMessageBox.critical(
                self, "YOLO Failed", f"Inference failed:\n{message}"
            )

        self._yolo_job = self._runBackgroundJob(
            'yolo', worker, on_done, on_error, title="Running YOLO",
        )

    def _applyYoloResult(self, result: dict):
        """Add YOLO shapes; undoable on the current image, else a write."""
        engine = "YOLO (low-spec)" if result.get('low_spec') else "YOLO"
        self._applyGeneratedShapes(result, engine)

    def _applyYoloCurrent(self, shapes):
        """Apply the open image's detections through the canvas (undoable)."""
        if not shapes:
            return
        self.canvas.appendShapes(shapes)
        self.saveAnnotation(silent=True)

    # ------------------------------------------------------------------
    # YOLO-E
    # ------------------------------------------------------------------
    def yoloeService(
        self, model_path: str, device: str = None, remote_config=None,
    ) -> YOLOEService:
        """Return the YOLO-E service for a model path + device, cached."""
        from annotation_engine.services.device import DEVICE_AUTO

        wanted = device or DEVICE_AUTO
        if is_remote_device(wanted):
            config = remote_config or self._remoteInferenceConfig()
            return RemoteYOLOEService(config, model_path)
        key = (model_path, wanted)
        service = self._yoloe_services.get(key)
        if service is None:
            service = YOLOEService(model_path, device=wanted)
            self._yoloe_services[key] = service
        return service

    def runYoloe(self, options: dict):
        """Run YOLO-E open-vocabulary segmentation in the background."""
        if not self.current_project_id:
            return
        project_id = self.current_project_id

        model_path = options.get('model_path')
        if not model_path:
            QMessageBox.warning(self, "YOLO-E", "Pick a model file first.")
            return
        mode = options.get('mode') or 'text'
        prompts = [p for p in (options.get('prompts') or []) if p]

        # Persist in-flight edits first: reference shapes are read from saved
        # annotations, so a box drawn a moment ago must be on disk already.
        self._flushAutosave()

        visual_specs = []
        if mode == 'visual':
            reference_image_ids = options.get('reference_image_ids')
            if not reference_image_ids:
                single = options.get('reference_image_id')
                reference_image_ids = [single] if single is not None else []
            references = [
                reference for reference in (
                    materialise_reference(
                        build_reference(self.current_project_id, int(image_id))
                    )
                    for image_id in reference_image_ids
                ) if reference
            ]
            visual_specs = [
                spec
                for reference in references
                for spec in visual_prompt_specs(reference)
            ]
            if not visual_specs:
                QMessageBox.warning(
                    self, "YOLO-E",
                    "The selected reference has no object boxes or polygons. "
                    "Annotate it first.",
                )
                return
        elif not prompts:
            QMessageBox.warning(self, "YOLO-E", "Enter at least one prompt.")
            return

        conf = float(options.get('conf') or 0.25)
        iou = float(options.get('iou') or 0.45)
        output = options.get('output') or 'polygon'
        device = options.get('device') or 'auto'
        scope = options.get('scope') or 'current'
        remote = is_remote_device(device)
        remote_config = None
        if remote:
            if mode == 'visual':
                QMessageBox.warning(
                    self, "YOLO-E",
                    "Remote GPU supports YOLO-E text prompts only in "
                    "Phase 1; use text prompts or a local device.",
                )
                return
            remote_config = self._requireRemoteConfig(options)
            if remote_config is None:
                return

        image_ids = self._resolveScopeImageIds(
            scope, options.get('image_ids')
        )
        if not image_ids:
            self._warnEmptyScope(scope, "YOLO-E")
            return

        tasks = []
        for image_id in image_ids:
            image = get_image(image_id)
            if not image:
                continue
            tasks.append({
                'image_id': image_id,
                'filename': image.get('filename') or str(image_id),
                'image': image,
            })
        if not tasks:
            return

        def worker(progress_callback=None):
            telemetry = _newRemoteTelemetry() if remote else None
            resolved, unavailable = self._resolveJobTasks(
                tasks, project_id, progress_callback
            )
            if not resolved:
                return {
                    'results': {}, 'device': '', 'output': output,
                    'unavailable': unavailable, 'failed': [],
                    'remote_timing': telemetry,
                }
            service = (
                self.yoloeService(
                    model_path, device, remote_config=remote_config,
                )
                if remote else self.yoloeService(model_path, device)
            )
            prefetcher = None
            try:
                # Prompts and the encoder are prepared once; every image reuses
                # the cached prompt embeddings.
                if mode == 'visual':
                    service.prepare_visual(
                        visual_specs,
                        lambda percent, message: progress_callback(
                            int(percent * 0.15), message
                        ),
                    )
                else:
                    service.prepare(
                        prompts,
                        lambda percent, message: progress_callback(
                            int(percent * 0.15), message
                        ),
                    )
                if remote:
                    prefetcher = ImagePrefetcher(
                        [task['image_path'] for task in resolved],
                    )
                results = {}
                failed = []
                total = len(resolved)
                if remote:
                    chunk_size = max(1, int(remote_config.batch_size))
                    for start in range(0, len(resolved), chunk_size):
                        chunk = resolved[start:start + chunk_size]
                        chunk_len = len(chunk)

                        def chunk_report(percent, message, _start=start,
                                         _len=chunk_len):
                            overall = int(
                                ((_start + (percent / 100.0) * _len)
                                 / total) * 100
                            )
                            progress_callback(
                                15 + int(overall * 0.85), message,
                            )

                        chunk_report(
                            0,
                            f"Running YOLO-E batch ({chunk_len} image(s))…",
                        )
                        items = []
                        tasks_by_id = {}
                        for task in chunk:
                            try:
                                encoded = _take_remote_image(prefetcher, task, remote_config)
                            except InterruptedError:
                                raise
                            except RemoteImageError as exc:
                                logger.warning(
                                    "Could not prepare image %s: %s",
                                    task['filename'], exc,
                                )
                                failed.append(task['filename'])
                                _recordRemoteOutcome(telemetry, ok=False)
                                continue
                            request_id = str(task['image_id'])
                            items.append({
                                'request_id': request_id,
                                'encoded': encoded,
                            })
                            tasks_by_id[request_id] = task
                        if not items:
                            continue
                        try:
                            batch_results = service.predict_batch(
                                items, None, conf, iou, output,
                                chunk_report,
                            )
                        except (InterruptedError, RemoteInferenceError):
                            raise
                        except Exception as exc:
                            logger.warning(
                                "YOLO-E remote batch failed (%d image(s)): %s",
                                len(items), exc,
                            )
                            for task in tasks_by_id.values():
                                failed.append(task['filename'])
                                _recordRemoteOutcome(telemetry, ok=False)
                            continue
                        for task in chunk:
                            request_id = str(task['image_id'])
                            if request_id not in tasks_by_id:
                                continue
                            result = batch_results.get(request_id)
                            if not isinstance(result, Mapping) or (
                                result.get('status') != 'ok'
                            ):
                                error = (
                                    result.get('error')
                                    if isinstance(result, Mapping) else None
                                )
                                logger.warning(
                                    "YOLO-E failed on image %s: %s",
                                    task['filename'],
                                    error or "remote batch error",
                                )
                                failed.append(task['filename'])
                                _recordRemoteOutcome(telemetry, ok=False)
                                continue
                            _recordRemoteOutcome(
                                telemetry, ok=True,
                                timing=result.get('timing'),
                            )
                            results[task['image_id']] = (
                                result.get('shapes') or []
                            )
                else:
                    for index, task in enumerate(resolved):
                        def report(percent, message, _i=index):
                            overall = int(
                                ((_i + (percent / 100)) / total) * 100
                            )
                            progress_callback(
                                15 + int(overall * 0.85), message,
                            )
                        try:
                            results[task['image_id']] = service.predict(
                                task['image_path'], None, conf, iou, output,
                                report,
                            )
                        except (InterruptedError, RemoteAuthError, RemoteConfigError):
                            raise
                        except Exception as exc:
                            logger.warning(
                                "YOLO-E failed on image %s: %s",
                                task['filename'], exc,
                            )
                            failed.append(task['filename'])
                            continue
            finally:
                if prefetcher is not None:
                    prefetcher.close()
                if remote:
                    service.unload()
            return {
                'results': results,
                'device': service.device_description,
                'output': output,
                'unavailable': unavailable,
                'failed': failed,
                'remote_timing': telemetry,
            }

        def on_done(result: dict):
            self._applyYoloeResult(result)
            self._reportUnavailableImages("YOLO-E", result)
            self._appendRemoteTimingToStatus(result)

        def on_error(message: str):
            QMessageBox.critical(
                self._auto_annotate_dialog or self, "YOLO-E Failed",
                f"Inference failed:\n{message}"
            )

        self._yoloe_job = self._runBackgroundJob(
            'yoloe', worker, on_done, on_error, title="Running YOLO-E",
        )

    def _applyYoloeResult(self, result: dict):
        """Add YOLO-E shapes; undoable on the current image, else a write."""
        self._applyGeneratedShapes(result, "YOLO-E")

    # ------------------------------------------------------------------
    # Keypoints (localise with YOLO-E/existing shapes, then extract points)
    # ------------------------------------------------------------------
    def dinov2Service(self, device: str = None):
        """Return the shared DINOv2 keypoint service for a device."""
        from annotation_engine.services.device import DEVICE_AUTO
        from annotation_engine.services.dinov2 import DINOv2KeypointService

        wanted = device or DEVICE_AUTO
        if is_remote_device(wanted):
            raise RemoteConfigError(
                "Remote GPU is not supported for DINOv2 keypoints yet "
                "(Phase 2); use a local device."
            )
        service = self._dinov2_services.get(wanted)
        if service is None:
            service = DINOv2KeypointService(device=wanted)
            self._dinov2_services[wanted] = service
        return service

    @staticmethod
    def _pointShape(label: str, x: float, y: float, group_id) -> dict:
        return {
            'label': label or 'keypoint',
            'points': [[float(x), float(y)]],
            'group_id': group_id,
            'description': '',
            'shape_type': 'point',
            'flags': {},
            'mask': None,
        }

    def runKeypoints(self, options: dict):
        """Run the two-stage keypoint pipeline in the background."""
        if not self.current_project_id:
            return
        project_id = self.current_project_id

        localizer = options.get('localizer') or 'text'
        method = options.get('method') or 'dinov2'
        model_path = options.get('model_path')
        prompts = [p for p in (options.get('prompts') or []) if p]
        reference_image_ids = options.get('reference_image_ids')
        if not reference_image_ids:
            fallback_id = options.get('reference_image_id')
            reference_image_ids = [fallback_id] if fallback_id is not None else []
        reference_image_ids = [int(i) for i in reference_image_ids]
        similarity = float(options.get('similarity_threshold') or 0.35)
        consensus = max(1, int(options.get('consensus_votes') or 1))
        margin = max(0, int(options.get('margin') or 0))
        centroid_label = (
            options.get('centroid_label') or 'centroid'
        ).strip() or 'centroid'
        device = options.get('device') or 'auto'
        scope = options.get('scope') or 'all'
        if is_remote_device(device):
            QMessageBox.warning(
                self, "Keypoints",
                "Remote GPU is not supported for keypoints yet (Phase 2); "
                "choose a local device.",
            )
            return
        # ``None`` lets the matcher detect left/right label pairs itself; an
        # empty list turns the pairing off.
        keypoint_pairs = (
            None if options.get('pair_keypoints', True) else []
        )

        # Persist in-flight edits before reading anything: a reference that was
        # annotated a moment ago (Ctrl+S return flow) must be on disk, or the
        # worker sees the old, point-less version.
        self._flushAutosave()

        # Build one reference per selected image.  The service APIs take lists,
        # so several references become a few-shot average.
        references = [
            ref for ref in (
                materialise_reference(
                    build_reference(self.current_project_id, image_id)
                )
                for image_id in reference_image_ids
            ) if ref
        ]
        reference_objects = [
            obj
            for ref in references
            for obj in objects_with_keypoints(ref)
        ]
        visual_specs = [
            spec
            for ref in references
            for spec in visual_prompt_specs(ref)
        ]

        logger.info(
            "Keypoint run: localizer=%s method=%s references=%s scope=%s "
            "prompts=%s pairs=%s",
            localizer, method, reference_image_ids, scope, prompts,
            'auto' if keypoint_pairs is None else len(keypoint_pairs),
        )

        if localizer in ('text', 'visual'):
            if not model_path:
                QMessageBox.warning(
                    self, "Keypoints", "Pick a YOLO-E model first."
                )
                return
            if localizer == 'text' and not prompts:
                QMessageBox.warning(
                    self, "Keypoints", "Enter at least one prompt."
                )
                return
            if localizer == 'visual' and not visual_specs:
                QMessageBox.warning(
                    self, "Keypoints",
                    "The selected reference has no object boxes or polygons.",
                )
                return
        if method in ('dinov2', 'both') and not reference_objects:
            QMessageBox.information(
                self, "Keypoints",
                "DINOv2 matching needs at least one annotated reference "
                "keypoint. Annotate a reference image or use the centroid "
                "method.",
            )
            return

        # The reference images already hold their own objects and points;
        # re-running on them mostly duplicates work.  Current-image scope still
        # allows an explicit run on a reference.
        exclude_references = (
            reference_image_ids if scope in ('all', 'selected') else ()
        )
        image_ids = self._resolveScopeImageIds(
            scope,
            options.get('image_ids'),
            exclude_ids=exclude_references,
        )
        if not image_ids:
            if scope == 'selected':
                QMessageBox.information(
                    self, "Keypoints",
                    "Every selected image is already a reference. Switch "
                    "“Images” to “Current image” to re-run on one of them.",
                )
            elif scope == 'all':
                QMessageBox.information(
                    self, "Keypoints",
                    "Every project image is already a reference. Switch "
                    "“Images” to “Current image” to re-run on one of them.",
                )
            else:
                QMessageBox.warning(
                    self, "No Image",
                    "Open an image before running keypoints.",
                )
            return

        tasks = []
        for image_id in image_ids:
            image = get_image(image_id)
            if not image:
                continue
            task = {
                'image_id': image_id,
                'filename': image.get('filename') or str(image_id),
                'image': image,
            }
            if localizer == 'existing':
                annotation = get_annotation(image_id)
                shapes = (
                    list(annotation['data'].get('shapes') or [])
                    if annotation else []
                )
                task['objects'] = [
                    shape for shape in shapes if is_object_shape(shape)
                ]
                task['shapes'] = shapes
            tasks.append(task)
        if not tasks:
            return

        # "Already-drawn objects" never detects anything: it only attaches
        # keypoints to objects already annotated on each target image.  When no
        # target has one, the run is guaranteed to write nothing, so explain
        # that instead of grinding through every image and reporting "no match".
        if localizer == 'existing':
            with_objects = [task for task in tasks if task.get('objects')]
            if not with_objects:
                QMessageBox.warning(
                    self._auto_annotate_dialog or self,
                    "Keypoints",
                    "“Already-drawn objects” only adds keypoints to objects "
                    "that are already annotated on each target image. None of "
                    f"the {len(tasks)} target image(s) has an object shape, so "
                    "there is nothing to attach points to.\n\n"
                    "Switch “Localize with” to “YOLO-E visual reference” (or "
                    "“YOLO-E text prompts”) to detect objects first.",
                )
                return

        def worker(progress_callback=None):
            resolved, unavailable = self._resolveJobTasks(
                tasks, project_id, progress_callback
            )
            tasks[:] = resolved

            service = None
            prepare_end = 0
            if tasks and localizer in ('text', 'visual'):
                prepare_end = 20
                service = self.yoloeService(model_path, device)

                def prepare_progress(percent, message):
                    progress_callback(int(percent * 0.20), message)

                if localizer == 'visual':
                    service.prepare_visual(visual_specs, prepare_progress)
                else:
                    service.prepare(prompts, prepare_progress)

            dinov2 = (
                self.dinov2Service(device)
                if tasks and method in ('dinov2', 'both') else None
            )

            errors = []

            # Stage 1: locate objects on every target image.  Prompt
            # preparation already filled 0–20%, so localisation owns 20–50%.
            # Reading existing shapes is quick and shares 0–10%.
            detections = {}
            total = len(tasks)
            if localizer == 'existing':
                stage_one_start, stage_one_end = 0, 10
            else:
                stage_one_start, stage_one_end = prepare_end, 50
            stage_two_start = stage_one_end
            for index, task in enumerate(tasks):
                if localizer == 'existing':
                    detections[task['image_id']] = task['objects']
                    progress_callback(
                        stage_one_start
                        + int(
                            ((index + 1) / total)
                            * (stage_one_end - stage_one_start)
                        ),
                        f"Reading objects {index + 1}/{total}",
                    )
                    continue

                def stage_one(percent, message, _i=index):
                    overall = (_i + percent / 100) / total
                    progress_callback(
                        stage_one_start
                        + int(overall * (stage_one_end - stage_one_start)),
                        message,
                    )

                try:
                    shapes = service.predict(
                        task['image_path'], None,
                        float(options.get('conf') or 0.25),
                        float(options.get('iou') or 0.45),
                        'polygon', stage_one,
                    )
                except Exception as exc:  # one bad image must not stop the run
                    logger.exception(
                        "YOLO-E localisation failed for %s", task['image_path']
                    )
                    errors.append({
                        'image_id': task['image_id'],
                        'filename': task['filename'],
                        'stage': 'localise',
                        'message': str(exc),
                    })
                    detections[task['image_id']] = []
                    continue
                detections[task['image_id']] = self._dedupeObjectShapes([
                    shape for shape in shapes if is_object_shape(shape)
                ])

            # Stage 2: extract keypoints for each detected/existing object.
            results = {}
            empty_images = []
            objects_found = 0
            images_with_objects = 0
            images_without_objects = []
            pair_collapsed = 0
            for index, task in enumerate(tasks):
                objects = detections.get(task['image_id']) or []
                objects_found += len(objects)
                if objects:
                    images_with_objects += 1
                else:
                    images_without_objects.append(task['image_id'])
                existing_shapes = task.get('shapes') or []
                next_id = next_group_id(
                    list(existing_shapes)
                    + (objects if localizer != 'existing' else [])
                )
                new_shapes = []
                updates = []
                point_count = 0

                for object_index, object_shape in enumerate(objects):
                    try:
                        polygon = shape_polygon(object_shape)
                        bbox = shape_bbox(object_shape)
                        label = object_shape.get('label') or 'object'
                        group_id = object_shape.get('group_id')

                        if group_id is None:
                            group_id = next_id
                            next_id += 1

                        if localizer == 'existing':
                            updates.append({
                                'label': label,
                                'bbox': bbox,
                                'group_id': group_id,
                            })
                        else:
                            object_shape['group_id'] = group_id
                            new_shapes.append(object_shape)

                        if method in ('centroid', 'both') and polygon:
                            centre = polygon_centroid(polygon)
                            if centre is not None:
                                new_shapes.append(self._pointShape(
                                    centroid_label, centre[0], centre[1],
                                    group_id,
                                ))
                                point_count += 1

                        if dinov2 is not None and polygon:
                            candidates = [
                                ref for ref in reference_objects
                                if (ref.get('label') or '').lower()
                                == label.lower()
                            ]
                            if not candidates:
                                # Few-shot references may word the class
                                # differently from the detector prompt.  Only
                                # borrow across labels when the references all
                                # describe one class; mixing classes would move
                                # a wheel onto a person.
                                reference_labels = {
                                    (ref.get('label') or '').lower()
                                    for ref in reference_objects
                                }
                                if len(reference_labels) == 1:
                                    candidates = reference_objects
                            matches = dinov2.match_in_object(
                                task['image_path'], polygon, candidates,
                                similarity_threshold=similarity,
                                margin=margin,
                                progress_callback=None,
                                pairs=keypoint_pairs,
                            )
                            minimum_votes = min(consensus, len(candidates))
                            for match in matches:
                                if match.get('votes', 1) < minimum_votes:
                                    continue
                                if match.get('collapsed'):
                                    pair_collapsed += 1
                                new_shapes.append(self._pointShape(
                                    match['label'], match['x'], match['y'],
                                    group_id,
                                ))
                                point_count += 1
                    except Exception as exc:
                        # Keep whatever this object already produced (its
                        # outline and centroid) and move on to the next one.
                        logger.exception(
                            "Keypoint extraction failed for %s object %s",
                            task['image_path'], object_index,
                        )
                        errors.append({
                            'image_id': task['image_id'],
                            'filename': task['filename'],
                            'stage': 'keypoints',
                            'message': str(exc),
                        })

                if new_shapes or updates:
                    results[task['image_id']] = {
                        'shapes': new_shapes,
                        'updates': updates,
                        'points': point_count,
                        'objects': len(objects),
                    }
                else:
                    empty_images.append(task['image_id'])

                progress_callback(
                    stage_two_start
                    + int(
                        ((index + 1) / total) * (100 - stage_two_start)
                    ),
                    f"Extracting keypoints {index + 1}/{total}",
                )

            logger.info(
                "Keypoint run finished: %s image(s) with shapes, %s empty, "
                "%s error(s)",
                len(results), len(empty_images), len(errors),
            )
            return {
                'results': results,
                'empty_images': empty_images,
                'errors': errors,
                'unavailable': unavailable,
                'task_count': len(tasks),
                'reference_count': len(references),
                'reference_names': [
                    ref.get('filename') for ref in references
                ],
                'localizer': localizer,
                'method': method,
                'similarity': similarity,
                'conf': float(options.get('conf') or 0.25),
                'objects_found': objects_found,
                'images_with_objects': images_with_objects,
                'images_without_objects': images_without_objects,
                'pair_collapsed': pair_collapsed,
                'device': (
                    service.device_description if service is not None
                    else (dinov2.device if dinov2 is not None else '')
                ),
            }

        def on_done(result: dict):
            self._applyKeypointResult(result)

        def on_error(message: str):
            QMessageBox.critical(
                self._auto_annotate_dialog or self, "Keypoints Failed",
                f"Keypoint transfer failed:\n{message}",
            )

        self._keypoint_job = self._runBackgroundJob(
            'dinov2_keypoint', worker, on_done, on_error,
            title="Extracting keypoints",
        )

    def _applyKeypointResult(self, result: dict):
        """Merge generated points and object-group updates into annotations.

        The results are written synchronously (not left to the autosave timer)
        and the window jumps to an image that actually received shapes, so the
        user sees the transfer immediately instead of staring at a reference
        image that was deliberately skipped.
        """
        results = result.get('results') or {}
        added_points = 0
        grouped_objects = 0
        others_changed = False
        current_changed = False
        touched_images: List[int] = []

        # Persist other images first and the open one last: saving the open
        # image refreshes labels and the grid, so it sees every other write.
        ordered = sorted(
            results.items(),
            key=lambda item: item[0] == self.current_image_id,
        )
        for image_id, payload in ordered:
            new_shapes = payload.get('shapes') or []
            updates = payload.get('updates') or []
            if not new_shapes and not updates:
                continue
            image = get_image(image_id)
            if not image:
                continue

            if image_id == self.current_image_id:
                shapes = self.canvas.getShapesData()
            else:
                annotation = get_annotation(image_id)
                shapes = (
                    list(annotation['data'].get('shapes') or [])
                    if annotation else []
                )

            for update in updates:
                index = self._findShapeIndex(shapes, update)
                if index is not None:
                    shapes[index]['group_id'] = update['group_id']
                    grouped_objects += 1

            for shape in new_shapes:
                if shape.get('shape_type') == 'point':
                    if self._hasEquivalentPoint(shapes, shape):
                        continue
                    shapes.append(shape)
                    added_points += 1
                    continue
                # Object shapes are re-detected on every run; keep one copy so
                # repeated runs do not stack identical polygons.
                if self._hasEquivalentObject(shapes, shape):
                    continue
                shapes.append(shape)
                grouped_objects += 1

            if image_id == self.current_image_id:
                self.canvas.applyShapes(shapes)
                # Persist now: relying on the 400 ms autosave timer means a
                # quick image switch can drop the freshly generated shapes.
                self.saveAnnotation(silent=True)
                current_changed = True
            else:
                self._saveShapesForImage(image, shapes)
                others_changed = True
            touched_images.append(image_id)

        if others_changed and not current_changed:
            self._syncGridAnnotations()

        produced = bool(added_points or grouped_objects)
        message = self._keypointSummary(
            result, added_points, grouped_objects
        )

        # While Auto Annotate is open it is application-modal, so any message
        # box must be parented to it or the user cannot dismiss it.
        parent = self._auto_annotate_dialog or self

        if not produced:
            # Nothing was written: keep the dialog open so the user can lower
            # the similarity or widen the scope without starting over.
            self.status_bar.showMessage(message, 15000)
            QMessageBox.information(
                parent, "Keypoints",
                message + self._keypointDiagnostics(result),
            )
            return

        # Close the modal dialog; otherwise the canvas update is invisible.
        dialog = self._auto_annotate_dialog
        if dialog is not None:
            dialog.accept()

        target = self._keypointTargetImage(touched_images)
        if target is not None and target != self.current_image_id:
            self.loadImage(target)

        # After navigation: loadImage writes its own status line.
        self.status_bar.showMessage(message, 15000)

        errors = list(result.get('errors') or [])
        errors.extend(
            {'filename': name, 'message': 'could not be read'}
            for name in (result.get('unavailable') or [])
        )
        if errors:
            # The dialog is closed by now, so the main window is the parent.
            QMessageBox.warning(
                self, "Keypoints Finished With Errors",
                message + self._keypointErrorDetails(errors),
            )

    def _keypointTargetImage(self, image_ids: List[int]) -> Optional[int]:
        """Pick the image to show after a run: current one if it changed."""
        if not image_ids:
            return None
        if self.current_image_id in image_ids:
            return self.current_image_id
        return image_ids[0]

    @staticmethod
    def _keypointModeLabel(result: dict) -> str:
        """Short human-readable description of the pipeline that ran."""
        localizers = {
            'text': 'text prompts',
            'visual': 'visual reference',
            'existing': 'already-drawn objects',
        }
        methods = {
            'centroid': 'centroid',
            'dinov2': 'DINOv2',
            'both': 'centroid + DINOv2',
        }
        localizer = localizers.get(result.get('localizer') or 'text')
        method = methods.get(result.get('method') or 'dinov2')
        if localizer and method:
            return f"{localizer} · {method}"
        return localizer or method or ""

    @classmethod
    def _keypointSummary(
        cls, result: dict, added_points: int, grouped_objects: int
    ) -> str:
        device = result.get('device')
        suffix = f" on {device}" if device else ""
        mode = cls._keypointModeLabel(result)
        prefix = f"Keypoints ({mode})" if mode else "Keypoints"
        empty = result.get('empty_images') or []
        errors = result.get('errors') or []
        unavailable = result.get('unavailable') or []
        processed = len(result.get('results') or {})
        without_objects = result.get('images_without_objects') or []
        detail = []
        if processed:
            detail.append(f"{processed} image(s)")
        if result.get('reference_count'):
            detail.append(f"{result['reference_count']} reference(s)")
        if empty:
            detail.append(f"{len(empty)} with no match")
        elif without_objects:
            detail.append(f"{len(without_objects)} without objects")
        if errors:
            detail.append(f"{len(errors)} failed")
        if unavailable:
            detail.append(f"{len(unavailable)} unavailable")
        summary = f" ({', '.join(detail)})" if detail else ""

        if added_points or grouped_objects:
            return (
                f"{prefix} added {added_points} point(s), linked "
                f"{grouped_objects} object(s){summary}{suffix}"
            )
        return f"{prefix} produced no new shapes{summary}{suffix}"

    @classmethod
    def _keypointDiagnostics(cls, result: dict) -> str:
        """Explain a run that wrote nothing, without guessing."""
        lines = []
        references = result.get('reference_names') or []
        if references:
            lines.append(
                "Reference(s): " + ", ".join(
                    str(name) for name in references if name
                )
            )
        if result.get('task_count'):
            lines.append(f"Images processed: {result['task_count']}")

        localizer = result.get('localizer') or 'text'
        objects_found = int(result.get('objects_found') or 0)
        empty = result.get('empty_images') or []
        errors = result.get('errors') or []
        unavailable = result.get('unavailable') or []

        if empty and objects_found:
            lines.append(
                "Objects were localized, but no keypoint matched in: "
                f"{len(empty)} image(s)"
            )
        elif empty:
            lines.append(f"No object localized in: {len(empty)} image(s)")
        if errors:
            lines.append(f"Errors: {len(errors)} (see the log for details)")
        if unavailable:
            lines.append(
                f"Could not read {len(unavailable)} image(s): "
                + ", ".join(str(name) for name in unavailable[:5])
                + (" …" if len(unavailable) > 5 else "")
            )

        collapsed = int(result.get('pair_collapsed') or 0)
        if collapsed:
            lines.append(
                f"{collapsed} left/right pair(s) put both eyes on the same "
                "spot and were saved as one point. That happens when the "
                "references mix viewpoints (frontal with profile) or the "
                "second eye is occluded; use references that all face the "
                "same way."
            )

        if objects_found:
            similarity = result.get('similarity')
            threshold = (
                f" (currently {similarity:.2f})"
                if isinstance(similarity, (int, float)) else ""
            )
            lines.append(
                "Objects were found, so localization is working. Lower "
                f"Similarity{threshold}, raise Consensus if several references "
                "are ticked, or switch the method to “Both” so centroid points "
                "are written even when DINOv2 finds nothing."
            )
        elif localizer == 'existing':
            lines.append(
                "“Already-drawn objects” does not detect anything; it only "
                "adds keypoints to objects already annotated on each target "
                "image. None of these images has one. Switch “Localize with” "
                "to “YOLO-E visual reference” or “YOLO-E text prompts” to "
                "detect objects first."
            )
        else:
            lines.append(
                "The localizer found no objects. Lower the detection "
                "confidence, make sure the reference boxes tightly frame the "
                "object, or switch Images to “Current image” to test one image "
                "first."
            )
        return "\n\n" + "\n".join(lines)

    @staticmethod
    def _keypointErrorDetails(errors: List[dict]) -> str:
        lines = []
        for error in errors[:5]:
            name = error.get('filename') or error.get('image_id')
            lines.append(f"• {name}: {error.get('message')}")
        if len(errors) > 5:
            lines.append(f"…and {len(errors) - 5} more (see the log).")
        return "\n\n" + "\n".join(lines)

    @classmethod
    def _hasEquivalentObject(cls, shapes: List[dict], candidate: dict) -> bool:
        """Whether an equivalent object outline is already annotated."""
        label = candidate.get('label')
        new_bounds = cls._polygonBounds(candidate.get('points') or [])
        if new_bounds is None:
            return False
        for shape in shapes:
            if (shape.get('shape_type') or '') == 'point':
                continue
            if (shape.get('label') or '') != label:
                continue
            bounds = cls._polygonBounds(shape.get('points') or [])
            if bounds is None:
                continue
            if all(
                abs(a - b) <= cls.POLYGON_MATCH_TOLERANCE
                for a, b in zip(bounds, new_bounds)
            ):
                return True
            # A re-run can shift a mask outline by more than the 2 px bound
            # tolerance; an almost-identical box is the same object.
            if cls._bboxIou(bounds, new_bounds) >= 0.9:
                return True
        return False

    @staticmethod
    def _bboxIou(a: List[float], b: List[float]) -> float:
        """Intersection-over-union of two ``[x1, y1, x2, y2]`` boxes."""
        width = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
        height = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
        intersection = width * height
        if intersection <= 0:
            return 0.0
        area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
        area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
        union = area_a + area_b - intersection
        return intersection / union if union else 0.0

    @classmethod
    def _dedupeObjectShapes(
        cls, shapes: List[dict], iou_threshold: float = 0.8
    ) -> List[dict]:
        """Drop near-identical detections of the same label.

        YOLO-E occasionally emits two masks for one object (slightly different
        outlines).  NMS works on boxes, so overlapping masks can slip through;
        anything above ``iou_threshold`` on the same label is one object.
        """
        kept: List[dict] = []
        kept_bounds: List[Optional[List[float]]] = []
        for shape in shapes:
            bounds = shape_bbox(shape)
            duplicate = False
            for other, other_bounds in zip(kept, kept_bounds):
                if (other.get('label') or '') != (shape.get('label') or ''):
                    continue
                if bounds is None or other_bounds is None:
                    continue
                if cls._bboxIou(bounds, other_bounds) >= iou_threshold:
                    duplicate = True
                    break
            if not duplicate:
                kept.append(shape)
                kept_bounds.append(bounds)
        return kept

    @classmethod
    def _findShapeIndex(cls, shapes: List[dict], update: dict):
        """Locate an existing object by label + bounds."""
        bbox = update.get('bbox')
        label = update.get('label')
        if not bbox:
            return None
        for index, shape in enumerate(shapes):
            if (shape.get('shape_type') or '') == 'point':
                continue
            if (shape.get('label') or '') != label:
                continue
            bounds = cls._polygonBounds(shape.get('points') or [])
            if bounds is None:
                continue
            if all(
                abs(a - b) <= cls.POLYGON_MATCH_TOLERANCE
                for a, b in zip(bounds, bbox)
            ):
                return index
        return None

    @classmethod
    def _hasEquivalentPoint(cls, shapes: List[dict], point: dict) -> bool:
        """Whether a point with this label already exists nearby."""
        points = point.get('points') or []
        if not points:
            return False
        x, y = float(points[0][0]), float(points[0][1])
        label = point.get('label')
        for shape in shapes:
            if (shape.get('shape_type') or '') != 'point':
                continue
            if (shape.get('label') or '') != label:
                continue
            existing = shape.get('points') or []
            if not existing:
                continue
            ex, ey = float(existing[0][0]), float(existing[0][1])
            if abs(ex - x) <= 2.0 and abs(ey - y) <= 2.0:
                return True
        return False

    def _applyGeneratedShapes(self, result: dict, engine: str) -> int:
        """Shared shape write-back for the auto-annotation services.

        Shapes for the open image go through the canvas so they are undoable;
        other images are written straight to the database and label file.
        """
        results = result.get('results') or {}
        added = 0
        others_changed = False
        current_changed = False

        # Open image last: saving it refreshes labels and the grid, so it must
        # see every other image's write first.
        ordered = sorted(
            results.items(),
            key=lambda item: item[0] == self.current_image_id,
        )
        for image_id, shapes in ordered:
            if not shapes:
                continue
            image = get_image(image_id)
            if not image:
                continue

            if image_id == self.current_image_id:
                self.canvas.appendShapes(shapes)
                self.saveAnnotation(silent=True)
                current_changed = True
            else:
                annotation = get_annotation(image_id)
                existing = annotation['data'].get('shapes', []) if annotation else []
                self._saveShapesForImage(image, list(existing) + list(shapes))
                others_changed = True
            added += len(shapes)

        if others_changed and not current_changed:
            self._syncGridAnnotations()

        device = result.get('device')
        suffix = f" on {device}" if device else ""
        if added:
            self.status_bar.showMessage(
                f"{engine} added {added} shape(s){suffix}", 6000
            )
        else:
            self.status_bar.showMessage(
                f"{engine} produced no detections", 5000
            )
        return added

    def downloadYoloeModel(self, options: dict):
        """Download a preset YOLO-E checkpoint into the models folder."""
        path = options.get('model_path')
        if not path:
            return
        name = os.path.basename(path)
        dialog = self._auto_annotate_dialog

        def worker(progress_callback=None):
            return str(download_yolo_model(
                name, progress_callback=progress_callback
            ))

        def on_done(saved: str):
            if dialog is not None:
                dialog._refreshYoloeModels()
                dialog.setProgress(100, "YOLO-E checkpoint ready")
            self.status_bar.showMessage(
                f"YOLO-E model saved to {saved}", 5000
            )

        def on_error(message: str):
            QMessageBox.critical(
                self, "Download Failed",
                f"Could not download the YOLO-E model:\n{message}",
            )

        if dialog is not None:
            dialog.setYoloeRunning(True)
        self._runBackgroundJob(
            'yoloe_download', worker, on_done, on_error,
            title=f"Downloading {name}",
        )

    def downloadYoloeTextEncoder(self, options: dict):
        """Download the MobileCLIP text encoder YOLO-E needs for prompts."""
        variant = options.get('variant') or 'mobileclip2:b'
        dialog = self._auto_annotate_dialog

        def worker(progress_callback=None):
            return str(ensure_yoloe_text_encoder(
                variant, progress_callback=progress_callback
            ))

        def on_done(saved: str):
            if dialog is not None:
                dialog.refreshYoloeStatus()
                dialog.setProgress(100, "YOLO-E text encoder ready")
            self.status_bar.showMessage(
                f"YOLO-E text encoder saved to {saved}", 5000
            )

        def on_error(message: str):
            QMessageBox.critical(
                self, "Download Failed",
                f"Could not download the YOLO-E text encoder:\n{message}",
            )

        if dialog is not None:
            dialog.setYoloeRunning(True)
        self._runBackgroundJob(
            'yoloe_encoder_download', worker, on_done, on_error,
            title="Downloading YOLO-E text encoder",
        )

    # ------------------------------------------------------------------
    # Grounding DINO
    # ------------------------------------------------------------------
    def _hfApiKey(self) -> str:
        encrypted = get_setting('hf_api_key_encrypted', '') or ''
        return self.encryption.decrypt(encrypted) if encrypted else ''

    def localGroundingDinoService(
        self, device: str = None, low_spec: bool = False, remote_config=None,
    ):
        """Return the shared Grounding DINO service for a (device, preset)."""
        from annotation_engine.services.device import DEVICE_AUTO

        wanted = device or DEVICE_AUTO
        if is_remote_device(wanted):
            config = remote_config or self._remoteInferenceConfig()
            return RemoteGroundingDINOService(config)
        key = (wanted, bool(low_spec))
        service = self._local_grounding_dino.get(key)
        if service is None:
            service = LocalGroundingDINOService(
                device=wanted, low_spec=bool(low_spec), token=self._hfApiKey(),
            )
            self._local_grounding_dino[key] = service
        return service

    def runGroundingDINO(self, options: dict):
        """Run Grounding DINO locally or on the remote worker with resume.

        The low-spec preset shrinks input resolution and caps CPU threads; on
        a machine the hardware profile flags as low-spec the device is forced
        to CPU as a safety measure, unless the user explicitly chose remote.
        Every finished image is written immediately, so an interrupted run
        keeps its progress and can be resumed from the remaining unannotated
        images.
        """
        if not self.current_project_id:
            return
        project_id = self.current_project_id
        engine = "grounding_dino"

        prompts = [p for p in (options.get('prompts') or []) if p]
        if not prompts:
            return
        threshold = float(options.get('threshold') or 0.3)
        low_spec = bool(options.get('low_spec'))
        device = options.get('device') or 'auto'
        scope = options.get('scope') or 'current'
        resume = bool(options.get('resume'))

        run_id = None
        image_order: List[int] = []
        scope_kind = scope

        if resume:
            run_record = get_resumable_engine_run(project_id, engine)
            if run_record:
                run_id = run_record['id']
                config = run_record.get('config') or {}
                prompts = [p for p in (config.get('prompts') or []) if p]
                threshold = float(config.get('threshold') or 0.3)
                low_spec = bool(config.get('low_spec'))
                device = config.get('device') or 'auto'
                scope_kind = config.get('scope_kind') or 'unannotated'
                image_order = [int(i) for i in run_record.get('image_order') or []]
            else:
                resume = False
        if not prompts:
            return

        remote = is_remote_device(device)
        remote_config = None
        if remote:
            remote_config = self._requireRemoteConfig(options)
            if remote_config is None:
                return
            # The remote GPU worker uses its own preset; local CPU tuning is
            # meaningless and must not be recorded as a low-spec run.
            low_spec = False

        if is_low_spec() and not remote:
            # Safety: a weak machine stays on CPU regardless of saved settings.
            device = DEVICE_CPU
            low_spec = True

        # Persist pending edits before scope resolution and background writes.
        self._flushAutosave()

        if resume:
            done = engine_done_ids(project_id, engine)
            image_ids = [i for i in image_order if i not in done]
        else:
            image_ids = self._resolveScopeImageIds(
                scope, options.get('image_ids'), engine=engine,
            )
            image_order = list(image_ids)

        if not image_ids:
            if resume and run_id is not None:
                update_engine_run(run_id, 'completed')
                self.status_bar.showMessage(
                    "Grounding DINO: no unannotated images remain.", 5000
                )
                return
            self._warnEmptyScope(scope, engine)
            return

        tasks = []
        for image_id in image_ids:
            image = get_image(image_id)
            if not image:
                continue
            tasks.append({
                'image_id': image_id,
                'filename': image.get('filename') or str(image_id),
                'image': image,
            })
        if not tasks:
            self._warnEmptyScope(scope, engine)
            return

        if run_id is None:
            run_id = create_engine_run(project_id, engine, {
                'prompts': prompts,
                'threshold': threshold,
                'low_spec': low_spec,
                'device': device,
                'scope_kind': scope_kind,
            }, image_order)

        open_image_id = self.current_image_id

        def worker(progress_callback=None):
            telemetry = _newRemoteTelemetry() if remote else None
            current_shapes = []
            failed: List[str] = []
            unavailable: List[str] = []
            others_changed = False
            total = len(tasks)
            thread_context = (
                nullcontext() if remote else inference_threads(low_spec)
            )
            with thread_context:
                service = (
                    self.localGroundingDinoService(
                        device, low_spec=low_spec,
                        remote_config=remote_config,
                    )
                    if remote
                    else self.localGroundingDinoService(
                        device, low_spec=low_spec,
                    )
                )
                prefetcher = None
                try:
                    loop_tasks = tasks
                    if remote:
                        loop_tasks, unavailable = self._resolveJobTasks(
                            tasks, project_id, progress_callback,
                        )
                        prefetcher = _build_remote_prefetcher(
                            remote_config, loop_tasks,
                        )
                    resolver = None if remote else self._remoteImageResolver(
                        project_id
                    )
                    try:
                        def _apply_task_detections(task, detections):
                            nonlocal current_shapes, others_changed
                            shapes = self._promptShapes(detections)
                            if task['image_id'] == open_image_id:
                                current_shapes = shapes
                            else:
                                if shapes:
                                    image = get_image(task['image_id'])
                                    annotation = get_annotation(
                                        task['image_id']
                                    )
                                    existing = (
                                        annotation['data'].get('shapes', [])
                                        if annotation else []
                                    )
                                    self._saveShapesForImage(
                                        image, list(existing) + shapes,
                                    )
                                    others_changed = True
                                upsert_engine_done(
                                    project_id, engine,
                                    task['image_id'],
                                )

                        if remote:
                            chunk_size = max(1, int(remote_config.batch_size))

                            for start in range(0, len(loop_tasks), chunk_size):
                                chunk = loop_tasks[start:start + chunk_size]
                                chunk_len = len(chunk)

                                def chunk_report(percent, message,
                                                 _start=start,
                                                 _len=chunk_len):
                                    overall = int(
                                        ((_start + (percent / 100.0) * _len)
                                         / total) * 100
                                    )
                                    if progress_callback is not None:
                                        progress_callback(overall, message)

                                chunk_report(
                                    0,
                                    f"Running Grounding DINO remote batch "
                                    f"({chunk_len} image(s))…",
                                )
                                items = []
                                tasks_by_id = {}
                                for task in chunk:
                                    try:
                                        encoded = _take_remote_image(prefetcher, task, remote_config)
                                    except InterruptedError:
                                        raise
                                    except RemoteImageError as exc:
                                        logger.warning(
                                            "Could not prepare image %s: %s",
                                            task['filename'], exc,
                                        )
                                        failed.append(task['filename'])
                                        _recordRemoteOutcome(
                                            telemetry, ok=False,
                                        )
                                        continue
                                    request_id = str(task['image_id'])
                                    items.append({
                                        'request_id': request_id,
                                        'encoded': encoded,
                                        'image_path': task.get('image_path'),
                                    })
                                    tasks_by_id[request_id] = task
                                if not items:
                                    continue

                                try:
                                    batch_results = service.detect_batch(
                                        items, prompts, threshold,
                                        chunk_report,
                                    )
                                except (
                                    InterruptedError, RemoteInferenceError,
                                ):
                                    raise
                                except Exception as exc:
                                    logger.warning(
                                        "Grounding DINO remote batch failed "
                                        "(%d image(s)): %s",
                                        len(items), exc,
                                    )
                                    for task in tasks_by_id.values():
                                        failed.append(task['filename'])
                                        _recordRemoteOutcome(
                                            telemetry, ok=False,
                                        )
                                    continue

                                for task in chunk:
                                    request_id = str(task['image_id'])
                                    if request_id not in tasks_by_id:
                                        continue
                                    result = batch_results.get(request_id)
                                    if not isinstance(result, Mapping) or (
                                        result.get('status') != 'ok'
                                    ):
                                        error = (
                                            result.get('error')
                                            if isinstance(result, Mapping)
                                            else None
                                        )
                                        logger.warning(
                                            "Grounding DINO failed on "
                                            "image %s: %s",
                                            task['filename'],
                                            error or "remote batch error",
                                        )
                                        failed.append(task['filename'])
                                        _recordRemoteOutcome(
                                            telemetry, ok=False,
                                        )
                                        continue
                                    _recordRemoteOutcome(
                                        telemetry, ok=True,
                                        timing=result.get('timing'),
                                    )
                                    _apply_task_detections(
                                        task, result.get('detections') or [],
                                    )
                        else:
                            for i, task in enumerate(loop_tasks):
                                # Reclaim garbage between images so a low-RAM
                                # machine stays clear of the OS OOM killer.
                                maybe_collect_memory()

                                # CPU low-spec: widen the thread pool while the
                                # GUI is idle, and shrink it back if the user
                                # starts interacting so the UI stays responsive.
                                retune = getattr(service, 'retune_threads', None)
                                if (low_spec and retune is not None
                                        and getattr(service, 'device', None)
                                        == DEVICE_CPU):
                                    retune(gui_idle_thread_count(), total - i)

                                def report(percent, message, _i=i):
                                    overall = int(
                                        ((_i + percent / 100) / total) * 100
                                    )
                                    if progress_callback is not None:
                                        progress_callback(overall, message)

                                try:
                                    path = resolver(task.get('image'))
                                except Exception as exc:
                                    logger.warning(
                                        "Could not resolve image %s: %s",
                                        task['filename'], exc,
                                    )
                                    path = None
                                if not path:
                                    unavailable.append(task['filename'])
                                    continue

                                try:
                                    detections = service.detect(
                                        path, prompts, threshold, report,
                                    )
                                except (
                                    InterruptedError, RemoteAuthError,
                                    RemoteConfigError,
                                ):
                                    raise
                                except Exception as exc:
                                    logger.warning(
                                        "Grounding DINO failed on image %s: %s",
                                        task['filename'], exc,
                                    )
                                    failed.append(task['filename'])
                                    _recordRemoteOutcome(telemetry, ok=False)
                                    continue
                                _recordRemoteOutcome(
                                    telemetry, ok=True,
                                    timing=getattr(
                                        service, 'last_timing', None,
                                    ),
                                )
                                _apply_task_detections(task, detections)
                    finally:
                        if resolver is not None:
                            close = getattr(resolver, 'close', None)
                            if close is not None:
                                close()
                finally:
                    if prefetcher is not None:
                        prefetcher.close()
                    if remote or low_spec:
                        service.unload()
            return {
                'run_id': run_id,
                'current_shapes': current_shapes,
                'open_image_id': open_image_id,
                'others_changed': others_changed,
                'failed': failed,
                'unavailable': unavailable,
                'low_spec': low_spec,
                'remote_timing': telemetry,
            }

        def on_done(result: dict):
            if result.get('current_shapes'):
                self._applyGroundingDinoCurrent(result['current_shapes'])
            if result.get('open_image_id') is not None:
                upsert_engine_done(
                    project_id, engine, result['open_image_id'],
                )
            if result.get('others_changed'):
                self._syncGridAnnotations()
            rid = result.get('run_id')
            if rid is not None:
                complete_engine_run(rid)
            done_count = len(engine_done_ids(project_id, engine))
            suffix = " (low-spec)" if result.get('low_spec') else ""
            self.status_bar.showMessage(
                f"Grounding DINO: {done_count} image(s) annotated{suffix}",
                8000,
            )
            self._reportUnavailableImages("Grounding DINO", result)
            self._appendRemoteTimingToStatus(result)
            dialog = self._auto_annotate_dialog
            if dialog is not None and hasattr(dialog, "updateScopeCounts"):
                dialog.updateScopeCounts()

        def on_error(message: str):
            if self.current_project_id == project_id:
                self._syncGridAnnotations()
            dialog = self._auto_annotate_dialog
            if dialog is not None and hasattr(dialog, "updateScopeCounts"):
                dialog.updateScopeCounts()
            if message == "Job cancelled":
                # Images finished before the interrupt were written
                # incrementally; surface them in the grid.
                self.status_bar.showMessage(
                    "Grounding DINO interrupted — progress saved; "
                    "resume from the dialog.",
                    10000,
                )
                return
            QMessageBox.critical(
                self, "Grounding DINO Failed", f"Inference failed:\n{message}"
            )

        self._grounding_dino_job = self._runBackgroundJob(
            'grounding_dino', worker, on_done, on_error,
            title="Running Grounding DINO",
        )

    @staticmethod
    def _promptShapes(detections):
        """Convert detection dicts into LabelMe rectangle shapes."""
        shapes = []
        for det in detections or []:
            box = det.get('box') or []
            if len(box) < 4:
                continue
            x1, y1, x2, y2 = box[:4]
            shapes.append({
                'label': det.get('label') or 'object',
                'points': [[x1, y1], [x2, y2]],
                'group_id': None,
                'description': '',
                'shape_type': 'rectangle',
                'flags': {},
                'mask': None,
            })
        return shapes

    def _applyGroundingDinoCurrent(self, shapes):
        """Apply the open image's detections through the canvas (undoable)."""
        if not shapes:
            return
        self.canvas.appendShapes(shapes)
        self.saveAnnotation(silent=True)

    # ------------------------------------------------------------------
    # Prompt OBB (Grounding DINO -> MobileSAM -> min-area rotated box)
    # ------------------------------------------------------------------
    def runPromptObb(self, options: dict):
        """Run the Grounding DINO → MobileSAM → oriented-box pipeline.

        DINO supplies an axis-aligned box per prompted object, MobileSAM turns
        each box into a mask, and ``cv2.minAreaRect`` fits the mask's tight
        rotated rectangle.  The mask is what supplies the geometry; neither
        model knows which way the object faces.
        """
        if not self.current_project_id:
            return
        project_id = self.current_project_id
        prompts = [p for p in (options.get('prompts') or []) if p]
        if not prompts:
            return

        threshold = float(options.get('threshold') or 0.3)
        min_mask_score = float(options.get('min_mask_score') or 0.0)
        fallback_box = bool(options.get('fallback_box', True))
        device = options.get('device') or 'auto'
        scope = options.get('scope') or 'current'
        remote = is_remote_device(device)
        remote_config = None
        if remote:
            remote_config = self._requireRemoteConfig(options)
            if remote_config is None:
                return

        image_ids = self._resolveScopeImageIds(
            scope, options.get('image_ids')
        )
        if not image_ids:
            self._warnEmptyScope(scope, "Prompt OBB")
            return

        self._flushAutosave()

        tasks = []
        for image_id in image_ids:
            image = get_image(image_id)
            if not image:
                continue
            tasks.append({
                'image_id': image_id,
                'filename': image.get('filename') or str(image_id),
                'image': image,
            })
        if not tasks:
            return

        def worker(progress_callback=None):
            telemetry = _newRemoteTelemetry() if remote else None
            resolved, unavailable = self._resolveJobTasks(
                tasks, project_id, progress_callback
            )
            if not resolved:
                return {
                    'results': {}, 'device': '',
                    'fallback_count': 0, 'dropped_count': 0,
                    'unavailable': unavailable, 'failed': [],
                    'remote_timing': telemetry,
                }
            detector = None
            segmenter = None
            remote_obb = None
            if remote:
                remote_obb = RemotePromptObbService(remote_config)
                device_label = remote_obb.device_description
            else:
                detector = self.localGroundingDinoService(device)
                device_label = detector.device_description
                segmenter = self.mobileSamService(device)
            results = {}
            failed = []
            fallback_count = 0
            dropped_count = 0
            total = len(resolved)
            prefetcher = (
                _build_remote_prefetcher(remote_config, resolved)
                if remote_obb is not None else None
            )

            try:
                if remote_obb is not None:
                    chunk_size = max(1, int(remote_config.batch_size))
                    for start in range(0, len(resolved), chunk_size):
                        chunk = resolved[start:start + chunk_size]
                        chunk_len = len(chunk)

                        def chunk_report(percent, message, _start=start,
                                         _len=chunk_len):
                            overall = int(
                                ((_start + (percent / 100.0) * _len)
                                 / total) * 100
                            )
                            if progress_callback is not None:
                                progress_callback(overall, message)

                        chunk_report(
                            0,
                            f"Running Prompt OBB batch "
                            f"({chunk_len} image(s))…",
                        )
                        items = []
                        tasks_by_id = {}
                        for task in chunk:
                            try:
                                encoded = _take_remote_image(prefetcher, task, remote_config)
                            except InterruptedError:
                                raise
                            except RemoteImageError as exc:
                                logger.warning(
                                    "Could not prepare image %s: %s",
                                    task['filename'], exc,
                                )
                                failed.append(task['filename'])
                                _recordRemoteOutcome(telemetry, ok=False)
                                results[task['image_id']] = []
                                continue
                            request_id = str(task['image_id'])
                            items.append({
                                'request_id': request_id,
                                'encoded': encoded,
                            })
                            tasks_by_id[request_id] = task
                        if not items:
                            continue
                        try:
                            batch_results = remote_obb.run_batch(
                                items, prompts,
                                threshold=threshold,
                                min_mask_score=min_mask_score,
                                fallback_box=fallback_box,
                                progress_callback=chunk_report,
                            )
                        except (InterruptedError, RemoteInferenceError):
                            raise
                        except Exception as exc:
                            logger.warning(
                                "Prompt OBB remote batch failed "
                                "(%d image(s)): %s", len(items), exc,
                            )
                            for task in tasks_by_id.values():
                                failed.append(task['filename'])
                                _recordRemoteOutcome(telemetry, ok=False)
                                results[task['image_id']] = []
                            continue
                        for task in chunk:
                            request_id = str(task['image_id'])
                            if request_id not in tasks_by_id:
                                continue
                            result = batch_results.get(request_id)
                            if not isinstance(result, Mapping) or (
                                result.get('status') != 'ok'
                            ):
                                error = (
                                    result.get('error')
                                    if isinstance(result, Mapping) else None
                                )
                                logger.warning(
                                    "Prompt OBB failed on image %s: %s",
                                    task['filename'],
                                    error or "remote batch error",
                                )
                                failed.append(task['filename'])
                                _recordRemoteOutcome(telemetry, ok=False)
                                results[task['image_id']] = []
                                continue
                            shapes = result.get('shapes') or []
                            fallback_count += int(
                                result.get('fallback_count') or 0
                            )
                            dropped_count += int(
                                result.get('dropped_count') or 0
                            )
                            _recordRemoteOutcome(
                                telemetry, ok=True,
                                timing=result.get('timing'),
                            )
                            results[task['image_id']] = shapes
                else:
                    for index, task in enumerate(resolved):
                        def report(percent, message, _i=index):
                            overall = int(
                                ((_i + (percent / 100)) / total) * 100
                            )
                            if progress_callback is not None:
                                progress_callback(overall, message)

                        # DINO owns the first 45% of an image and MobileSAM
                        # the rest: a mask cannot exist before its box does.
                        def detect_report(percent, message, _report=report):
                            _report(int(percent * 0.45), message)

                        def segment_report(percent, message, _report=report):
                            _report(45 + int(percent * 0.55), message)

                        shapes = []
                        try:
                            detections = detector.detect(
                                task['image_path'], prompts, threshold,
                                detect_report,
                            )
                            usable = [
                                (
                                    det.get('box') or [],
                                    det.get('label') or 'object',
                                )
                                for det in detections
                                if len(det.get('box') or []) >= 4
                            ]
                            if usable:
                                entries = segmenter.segment_oriented(
                                    task['image_path'],
                                    [box[:4] for box, _ in usable],
                                    [label for _, label in usable],
                                    segment_report,
                                    min_score=min_mask_score,
                                )
                                used = set()
                                for prompt_index, label, corners in entries:
                                    used.add(prompt_index)
                                    shapes.append(oriented_shape(label, corners))
                                missing = len(usable) - len(used)
                                if missing:
                                    if fallback_box:
                                        for prompt_index, (box, label) in enumerate(
                                                usable):
                                            if prompt_index in used:
                                                continue
                                            shapes.append(
                                                fallback_rectangle_shape(
                                                    label, box,
                                                )
                                            )
                                        fallback_count += missing
                                    else:
                                        dropped_count += missing
                        except (InterruptedError, RemoteAuthError, RemoteConfigError):
                            raise
                        except Exception as exc:
                            # One unreadable image must not abort a multi-image
                            # run.
                            logger.warning(
                                "Prompt OBB failed on image %s: %s",
                                task['filename'], exc,
                            )
                            failed.append(task['filename'])
                            shapes = []

                        results[task['image_id']] = shapes
            finally:
                if prefetcher is not None:
                    prefetcher.close()
                if remote_obb is not None:
                    remote_obb.unload()

            return {
                'results': results,
                'device': device_label,
                'fallback_count': fallback_count,
                'dropped_count': dropped_count,
                'unavailable': unavailable,
                'failed': failed,
                'remote_timing': telemetry,
            }

        def on_done(result: dict):
            added = self._applyGeneratedShapes(result, "Prompt OBB")
            notes = []
            fallbacks = result.get('fallback_count') or 0
            dropped = result.get('dropped_count') or 0
            if fallbacks:
                notes.append(f"{fallbacks} box(es) kept axis-aligned")
            if dropped:
                notes.append(f"{dropped} box(es) dropped (no mask)")
            if added and notes:
                self.status_bar.showMessage(
                    f"Prompt OBB added {added} shape(s); " + ", ".join(notes),
                    6000,
                )
            self._reportUnavailableImages("Prompt OBB", result)
            self._appendRemoteTimingToStatus(result)

        def on_error(message: str):
            QMessageBox.critical(
                self, "Prompt OBB Failed", f"Inference failed:\n{message}"
            )

        self._prompt_obb_job = self._runBackgroundJob(
            'prompt_obb', worker, on_done, on_error,
            title="Running Prompt OBB",
        )
