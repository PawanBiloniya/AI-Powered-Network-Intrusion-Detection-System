"""
routes/auth_routes.py
==========================================================
Authentication Module.

Session-based login/logout using Flask-Login. The single
`User` model (database.py) supports two roles: "admin" and
"analyst" -- role is exposed on `current_user` for templates and
for the @admin_required decorator (utils/decorators.py) guarding
sensitive routes (e.g. Settings' user management).
==========================================================
"""

from datetime import datetime, timezone

from flask import Blueprint, render_template, redirect, url_for, request, flash, jsonify
from flask_login import login_user, logout_user, login_required, current_user

from database import db, User
from utils.logger import get_logger

logger = get_logger(__name__)

auth_bp = Blueprint("auth", __name__)


@auth_bp.route("/login", methods=["GET", "POST"])
def login():
    if current_user.is_authenticated:
        return redirect(url_for("dashboard.index"))

    if request.method == "POST":
        username = (request.form.get("username") or "").strip()
        password = request.form.get("password") or ""

        user = User.query.filter_by(username=username).first()

        if user is None or not user.check_password(password):
            logger.warning("Failed login attempt for username='%s'", username)
            flash("Invalid username or password.", "error")
            return render_template("login.html"), 401

        if not user.is_active_flag:
            flash("This account has been disabled. Contact an administrator.", "error")
            return render_template("login.html"), 403

        login_user(user, remember=request.form.get("remember") == "on")
        user.last_login = datetime.now(timezone.utc)
        db.session.commit()

        logger.info("User '%s' logged in", username)
        next_url = request.args.get("next")
        return redirect(next_url or url_for("dashboard.index"))

    return render_template("login.html")


@auth_bp.route("/logout")
@login_required
def logout():
    username = current_user.username
    logout_user()
    logger.info("User '%s' logged out", username)
    flash("You have been logged out.", "success")
    return redirect(url_for("auth.login"))


@auth_bp.route("/api/auth/me")
@login_required
def me():
    """Returns the currently authenticated user's profile as JSON."""
    return jsonify(current_user.to_dict())
