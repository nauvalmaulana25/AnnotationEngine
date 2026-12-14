"""The shared background-job manager and progress dialog."""

from PySide6.QtWidgets import QMessageBox
from annotation_engine.ui.dialogs.progress_dialog import ProgressDialog


class JobsMixin:

    def _runBackgroundJob(self, job_type: str, worker, on_done, on_error,
                          *, title: str) -> str:
        """Run ``worker`` off the UI thread and report its outcome.

        The job queue injects a ``progress_callback`` keyword argument, so
        workers must accept one. Signals are queued to the main thread, so
        connecting after ``enqueue`` cannot miss the result.
        """
        holder: dict = {}

        def run(progress_callback=None):
            try:
                holder['result'] = worker(progress_callback=progress_callback)
                return {'ok': True}
            except Exception as exc:  # reported through the job's error signal
                holder['error'] = str(exc)
                raise

        if job_type == 'mobile_sam' and self._auto_annotate_dialog is not None:
            self._auto_annotate_dialog.setMobileSamRunning(True)
        if job_type == 'yolo' and self._auto_annotate_dialog is not None:
            self._auto_annotate_dialog.setYoloRunning(True)
        if job_type == 'yolo_download' and self._auto_annotate_dialog is not None:
            self._auto_annotate_dialog.setYoloRunning(True)
        if job_type == 'yoloe' and self._auto_annotate_dialog is not None:
            self._auto_annotate_dialog.setYoloeRunning(True)
        if job_type == 'grounding_dino' and self._auto_annotate_dialog is not None:
            self._auto_annotate_dialog.setGroundingDinoRunning(True)
        if job_type == 'prompt_obb' and self._auto_annotate_dialog is not None:
            self._auto_annotate_dialog.setPromptObbRunning(True)
        if job_type == 'dinov2_keypoint' and self._auto_annotate_dialog is not None:
            self._auto_annotate_dialog.setKeypointsRunning(True)
        if job_type == 'sync':
            self._sync_progress = ProgressDialog(
                title, "Uploading annotations and snapshot…", self
            )
            self._sync_progress.setBusy("Connecting to the server…")
            self._sync_progress.show()
            if self.toolbar is not None:
                self.toolbar.sync_action.setEnabled(False)

        job_id = self.job_queue.enqueue(job_type, run)
        holder['job_id'] = job_id
        holder['job_type'] = job_type

        if job_type == 'sync' and self._sync_progress is not None:
            self._sync_progress.cancelled.connect(
                lambda: self.job_queue.cancel_job(job_id)
            )

        def finished(finished_id: str, _result: dict):
            if finished_id != job_id:
                return
            self._detachJobHandlers(finished, failed)
            on_done(holder.get('result'))
            # Drop the entry only after the callback ran: the holder is what
            # keeps these closures alive for the signal connection.
            self._managed_jobs.pop(job_id, None)
            self._finishManagedJob(job_type)

        def failed(failed_id: str, message: str):
            if failed_id != job_id:
                return
            self._detachJobHandlers(finished, failed)
            on_error(holder.get('error') or message)
            self._managed_jobs.pop(job_id, None)
            self._finishManagedJob(job_type)

        holder['handlers'] = (finished, failed)
        self._managed_jobs[job_id] = holder
        self.job_queue.jobFinished.connect(finished)
        self.job_queue.jobFailed.connect(failed)
        return job_id

    def _detachJobHandlers(self, finished, failed):
        """Disconnect a job's one-shot result handlers."""
        try:
            self.job_queue.jobFinished.disconnect(finished)
        except (RuntimeError, TypeError):
            pass
        try:
            self.job_queue.jobFailed.disconnect(failed)
        except (RuntimeError, TypeError):
            pass

    def _finishManagedJob(self, job_type: str):
        """Clear per-job UI state once a self-managed job settles."""
        if job_type == 'mobile_sam':
            self._mobile_sam_job = None
            if self._auto_annotate_dialog is not None:
                self._auto_annotate_dialog.setMobileSamRunning(False)
        elif job_type == 'yolo':
            self._yolo_job = None
            if self._auto_annotate_dialog is not None:
                self._auto_annotate_dialog.setYoloRunning(False)
        elif job_type == 'yolo_download':
            if self._auto_annotate_dialog is not None:
                self._auto_annotate_dialog.refreshYoloStatus()
                self._auto_annotate_dialog.setYoloRunning(False)
        elif job_type == 'yoloe':
            self._yoloe_job = None
            if self._auto_annotate_dialog is not None:
                self._auto_annotate_dialog.setYoloeRunning(False)
        elif job_type in ('yoloe_download', 'yoloe_encoder_download'):
            if self._auto_annotate_dialog is not None:
                self._auto_annotate_dialog.refreshYoloeStatus()
                self._auto_annotate_dialog.setYoloeRunning(False)
        elif job_type == 'grounding_dino':
            self._grounding_dino_job = None
            if self._auto_annotate_dialog is not None:
                self._auto_annotate_dialog.setGroundingDinoRunning(False)
        elif job_type == 'prompt_obb':
            self._prompt_obb_job = None
            if self._auto_annotate_dialog is not None:
                self._auto_annotate_dialog.setPromptObbRunning(False)
        elif job_type == 'dinov2_keypoint':
            self._keypoint_job = None
            if self._auto_annotate_dialog is not None:
                self._auto_annotate_dialog.setKeypointsRunning(False)
        elif job_type == 'sync':
            self._sync_job = None
            self._closeSyncProgress()
            if self.toolbar is not None:
                self.toolbar.sync_action.setEnabled(True)
        elif job_type == 'backup_toggle':
            self._backup_job = None
            self._closeBackupProgress()

    def onJobStarted(self, job_id: str):
        if job_id in self._managed_jobs:
            # Managed jobs drive their own dialog instead of the modal
            # progress window.
            if self._managed_jobs[job_id].get('job_type') == 'sync':
                if self._sync_progress is not None:
                    self._sync_progress.setBusy("Connecting to the server…")
                return
            if self._managed_jobs[job_id].get('job_type') == 'backup_toggle':
                if self._backup_progress is not None:
                    self._backup_progress.setBusy("Preparing…")
                return
            if self._auto_annotate_dialog is not None:
                self._auto_annotate_dialog.setProgress(0, "Starting...")
            if getattr(self, "_export_dialog", None) is not None:
                self._export_dialog.setServerProgress(0, "Starting…")
            return
        self.showProgressDialog(f"Job {job_id}", "Starting...")

    def onJobProgress(self, job_id: str, progress: int, message: str):
        if job_id in self._managed_jobs:
            if self._managed_jobs[job_id].get('job_type') == 'sync':
                if self._sync_progress is not None:
                    self._sync_progress.setProgress(progress, message)
                return
            if self._managed_jobs[job_id].get('job_type') == 'backup_toggle':
                if self._backup_progress is not None:
                    self._backup_progress.setProgress(progress, message)
                return
            if self._auto_annotate_dialog is not None:
                self._auto_annotate_dialog.setProgress(progress, message)
            if getattr(self, "_export_dialog", None) is not None:
                self._export_dialog.setServerProgress(progress, message)
            return
        if self.progress_dialog:
            self.progress_dialog.setProgress(progress, message)

    def onJobFinished(self, job_id: str, result: dict):
        if job_id in self._managed_jobs:
            # Self-managed jobs report through their own callbacks, which also
            # own the cleanup of this entry.
            return
        self.hideProgressDialog()
        self.handleAutoAnnotateResult(job_id, result)
        QMessageBox.information(self, "Complete", f"Job {job_id} completed.")

    def onJobFailed(self, job_id: str, error: str):
        if job_id in self._managed_jobs:
            return
        self.hideProgressDialog()
        QMessageBox.critical(self, "Job Failed", f"Job {job_id} failed:\n{error}")

    def showProgressDialog(self, title: str, message: str):
        self.progress_dialog = ProgressDialog(title, message, self)
        self.progress_dialog.show()

    def hideProgressDialog(self):
        if self.progress_dialog:
            self.progress_dialog.close()
            self.progress_dialog = None

    def handleAutoAnnotateResult(self, job_id: str, result: dict):
        if 'annotations' in result and self.current_image_id:
            self.canvas.loadShapes(result['annotations'])
            self.syncLabelsFromShapes()
            self._markDirty()
