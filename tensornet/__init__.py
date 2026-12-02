from importlib.metadata import version, PackageNotFoundError

try:
    __version__ = version("tensornet")
except PackageNotFoundError:
    # package is not installed
    pass
