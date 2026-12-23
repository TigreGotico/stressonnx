"""Single download layer: resolve model files from the HuggingFace Hub cache."""
import logging
import os
import time

from huggingface_hub import hf_hub_download
from huggingface_hub.errors import EntryNotFoundError, HfHubHTTPError

from stressonnx.errors import ModelDownloadError
from stressonnx.registry import HF_REPO_ID, HF_REPO_REVISION

LOG = logging.getLogger("stressonnx")


def _download_files(hf_subdir: str, filenames: list, cache_dir: str | None = None,
                    model_id: str | None = None) -> dict:
    """Fetch *filenames* of *hf_subdir* at :data:`HF_REPO_REVISION`; return ``{name: local_path}``.

    With ``cache_dir=None`` the files go in the Hugging Face cache, so
    ``HF_HOME`` and ``HF_HUB_OFFLINE`` apply.  With a *cache_dir*, a file is
    at ``cache_dir/hf_subdir/name``, and a non-empty file there is used with
    no network access.  *model_id* names the model in errors.  Raises
    :class:`ModelDownloadError` when a file cannot be fetched.
    """
    display_id = model_id or hf_subdir
    paths = {}
    fetched = 0
    t0 = time.monotonic()
    for fname in filenames:
        hf_path = f"{hf_subdir}/{fname}"
        if cache_dir is not None:
            local = os.path.join(cache_dir, hf_subdir, fname)
            if os.path.exists(local) and os.path.getsize(local) > 0:
                paths[fname] = local
                continue
        try:
            if fetched == 0:
                LOG.info("Resolving model files for %s (%s@%s) …",
                         display_id, HF_REPO_ID, HF_REPO_REVISION[:12])
            fetched += 1
            paths[fname] = hf_hub_download(
                repo_id=HF_REPO_ID,
                filename=hf_path,
                revision=HF_REPO_REVISION,
                local_dir=cache_dir,
            )
        # Programming errors (TypeError …) propagate: they must not start
        # the fallback chain or a cooldown.
        except (OSError, HfHubHTTPError, EntryNotFoundError) as exc:
            raise ModelDownloadError(display_id, hf_path, exc,
                                     repo_id=HF_REPO_ID) from exc
    if fetched:
        LOG.info("Model files for %s ready (%d file(s), %.1fs).",
                 display_id, fetched, time.monotonic() - t0)
    return paths
