"""Reject the removed camera-repositioning protocol, including legacy requests.

The action schema no longer exposes this feature. Retain a negative guard so
an old prompt cannot smuggle the former exception through runtime validation.
"""


def reject_active_view(response):
    if isinstance(response, dict) and response.get('active_view') is not None:
        raise ValueError('Use wall_camera_view for an observation-only move; legacy active_view payloads are not supported (active_view has been removed).')
