# SPDX-License-Identifier: GPL-3.0-or-later
"""One Cohere Transcribe 2 Nano child per queue job, using the bounded shared worker transport."""

import logging

from .transcribe_runtime import requested_backend
from .whistle_client import SpeechModelClient

LOG = logging.getLogger(__name__)


class CohereClient(SpeechModelClient):
    worker_name = "CohereTranscribe"
    worker_script = "cohere_worker.py"

    _cpu_only = False

    def start(self):
        try:
            return super().start()
        except (RuntimeError, OSError):
            if self.cancelled.is_set() or self._cpu_only or requested_backend(self.runtime) == "cpu":
                raise
            # A driver can terminate the child before the native adapter can recover.
            # No job has been sent yet. Never replay partially published events.
            LOG.warning("Cohere GPU startup failed. Retrying once on CPU.")
            self._cpu_only = True
            return super().start()

    def worker_environment(self):
        env = super().worker_environment()
        if self._cpu_only:
            env["ZIRMETO_COHERE_BACKEND"] = "cpu"
        # Do not let an inherited ggml override load an extra backend.
        env.pop("GGML_BACKEND_PATH", None)
        # Ensure libtranscribe.so finds companion libggml*.so in the private bundle directory.
        runtime_dir = str(self.runtime if self.runtime.is_dir() else self.runtime.parent)
        existing = env.get("LD_LIBRARY_PATH")
        env["LD_LIBRARY_PATH"] = f"{runtime_dir}:{existing}" if existing else runtime_dir
        return env
