"""Public download failure type."""

class DownloadError(RuntimeError):
    """Raised when a dataset cannot be downloaded after all retry attempts."""
