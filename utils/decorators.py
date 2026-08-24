"""
utils/decorators.py
==========================================================
Shared Flask route decorators used across the blueprint modules.
==========================================================
"""

from functools import wraps

from flask import jsonify, abort
from flask_login import current_user


def admin_required(view_func):
    """
    Restricts a route to authenticated users with role == 'admin'.
    Must be combined with @login_required (or placed on a route
    already behind a login-required blueprint) so `current_user`
    is guaranteed to be authenticated before this check runs.
    """

    @wraps(view_func)
    def wrapped(*args, **kwargs):
        if not current_user.is_authenticated:
            abort(401)
        if not current_user.is_admin():
            abort(403)
        return view_func(*args, **kwargs)

    return wrapped


def api_login_required(view_func):
    """
    Like flask_login's @login_required, but returns a JSON 401
    instead of redirecting to the login page -- appropriate for
    /api/* endpoints consumed by JavaScript (fetch) rather than
    full-page navigation.
    """

    @wraps(view_func)
    def wrapped(*args, **kwargs):
        if not current_user.is_authenticated:
            return jsonify({"error": "Authentication required."}), 401
        return view_func(*args, **kwargs)

    return wrapped
