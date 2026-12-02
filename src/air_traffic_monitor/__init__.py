"""Air Traffic Monitor: live air picture of Herzliya airport from its tower frequency."""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("air-traffic-monitor")
except PackageNotFoundError:  # running from a source tree that was never installed
    __version__ = "0.0.0"
