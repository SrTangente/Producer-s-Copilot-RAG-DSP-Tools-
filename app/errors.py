"""Errors whose message is safe to show the visitor (a light module: jobs.py needs no DSP)."""


class InputError(ValueError):
    """An upload could not be used; the message names it and is safe to show the visitor."""
