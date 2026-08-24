"""
routes/settings_routes.py
==========================================================
Settings page: account/password management for every user, plus
basic user administration for admins. Theme (dark mode) is a
purely client-side preference handled in the Phase 5 frontend.
==========================================================
"""

from flask import Blueprint, render_template, request, jsonify
from flask_login import login_required, current_user

from database import db, User
from utils.decorators import api_login_required, admin_required
from utils.logger import get_logger

logger = get_logger(__name__)

settings_bp = Blueprint("settings", __name__)


@settings_bp.route("/settings")
@login_required
def index():
    users = User.query.order_by(User.created_at.asc()).all() if current_user.is_admin() else []
    return render_template("settings.html", users=users)


@settings_bp.route("/api/settings/change-password", methods=["POST"])
@api_login_required
def change_password():
    data = request.get_json(silent=True) or {}
    current_password = data.get("current_password", "")
    new_password = data.get("new_password", "")

    if not current_user.check_password(current_password):
        return jsonify({"error": "Current password is incorrect."}), 400
    if len(new_password) < 8:
        return jsonify({"error": "New password must be at least 8 characters."}), 400

    current_user.set_password(new_password)
    db.session.commit()
    logger.info("User '%s' changed their password", current_user.username)
    return jsonify({"message": "Password updated successfully."})


@settings_bp.route("/api/settings/users", methods=["GET"])
@admin_required
def list_users():
    return jsonify([u.to_dict() for u in User.query.order_by(User.created_at.asc()).all()])


@settings_bp.route("/api/settings/users", methods=["POST"])
@admin_required
def create_user():
    data = request.get_json(silent=True) or {}
    username = (data.get("username") or "").strip()
    password = data.get("password") or ""
    role = data.get("role", "analyst")

    if not username or len(password) < 8:
        return jsonify({"error": "Username is required and password must be at least 8 characters."}), 400
    if role not in ("admin", "analyst"):
        return jsonify({"error": "role must be 'admin' or 'analyst'."}), 400
    if User.query.filter_by(username=username).first() is not None:
        return jsonify({"error": "Username already exists."}), 409

    user = User(username=username, role=role)
    user.set_password(password)
    db.session.add(user)
    db.session.commit()

    logger.info("Admin '%s' created new user '%s' (role=%s)", current_user.username, username, role)
    return jsonify(user.to_dict()), 201


@settings_bp.route("/api/settings/users/<int:user_id>", methods=["DELETE"])
@admin_required
def delete_user(user_id):
    if user_id == current_user.id:
        return jsonify({"error": "You cannot delete your own account."}), 400

    user = User.query.get_or_404(user_id)
    db.session.delete(user)
    db.session.commit()
    logger.info("Admin '%s' deleted user '%s'", current_user.username, user.username)
    return jsonify({"deleted": True, "id": user_id})
