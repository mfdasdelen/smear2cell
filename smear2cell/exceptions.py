"""Exception hierarchy for smear2cell.

A single root exception (:class:`Smear2CellError`) makes it easy for callers to
catch anything raised deliberately by the package while still distinguishing the
specific failure modes below.
"""

from __future__ import annotations


class Smear2CellError(Exception):
    """Base class for every error raised by smear2cell."""


class SlideReadError(Smear2CellError):
    """A slide could not be opened or a region could not be decoded."""


class UnsupportedSlideError(SlideReadError):
    """No registered reader knows how to open the given path."""


class MissingDependencyError(Smear2CellError):
    """An optional third-party dependency is required but not installed.

    Raised lazily, only when a feature that needs the dependency is actually
    used, so that ``import smear2cell`` succeeds with just the core deps.
    """

    def __init__(self, package: str, feature: str, extra: str | None = None) -> None:
        hint = f"pip install {package}"
        if extra is not None:
            hint = f"pip install 'smear2cell[{extra}]'  (or: {hint})"
        message = (
            f"{feature} requires the optional dependency '{package}', which is not "
            f"installed.\nInstall it with:\n    {hint}"
        )
        super().__init__(message)
        self.package = package
        self.feature = feature


class ConfigurationError(Smear2CellError):
    """A configuration value is invalid or two options are inconsistent."""


class DetectionError(Smear2CellError):
    """A detector produced output that could not be interpreted."""
