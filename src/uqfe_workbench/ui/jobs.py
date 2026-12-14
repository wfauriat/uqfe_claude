"""Qt glue for background work: INTERFACE STUB (frozen API, WP5).

- ``run_in_thread``: run a plain-Python services call in a QThreadPool; deliver result / error /
  progress through Qt signals on the GUI thread.
- ``RunnerBridge``: polls ``services.runners.RunnerPool.poll()`` with a QTimer and re-emits events
  as signals (job_status(JobInfo), job_progress(str, dict), log_record(dict),
  job_result(str, object),
  job_error(str, str)).
"""

from __future__ import annotations
