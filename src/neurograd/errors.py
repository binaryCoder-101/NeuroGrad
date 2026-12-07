"""Errors the web API reports back as user-facing messages instead of crashes.

Kept free of NumPy imports so :mod:`neurograd.web_api` can import it eagerly.
"""


class ConfigError(ValueError):
    """A training configuration that can't be used, with a message meant for the user."""
