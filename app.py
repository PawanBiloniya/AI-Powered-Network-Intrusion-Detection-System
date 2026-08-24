"""
app.py
==========================================================
Flask application entrypoint / factory.

Wires together:
  - config.py            (environment configuration)
  - database.py           (SQLAlchemy models + init_db)
  - Flask-Login            (session-based authentication)
  - Every route blueprint  (routes/*.py)

Run directly for local development:
    python app.py

For production, use a WSGI server against the `app` object, e.g.:
    gunicorn "app:create_app()"
==========================================================
"""

import os

from flask import Flask, jsonify, render_template, request
from flask_login import LoginManager

from config import Config, get_config
from database import db, init_db, User
from utils.logger import get_logger

logger = get_logger(__name__)

login_manager = LoginManager()
login_manager.login_view = "auth.login"
login_manager.login_message = "Please log in to access this page."
login_manager.login_message_category = "info"


@login_manager.user_loader
def load_user(user_id):
    return db.session.get(User, int(user_id))


def create_app(config_name: str = None) -> Flask:
    """
    Application factory. `config_name` selects one of the classes
    in config.config_by_name ("development" | "testing" |
    "production"); defaults to the FLASK_ENV environment variable.
    """
    app = Flask(__name__, template_folder="templates", static_folder="static")

    config_class = get_config() if config_name is None else _resolve_config(config_name)
    app.config.from_object(config_class)
    config_class.init_app(app)

    init_db(app)
    login_manager.init_app(app)

    _register_blueprints(app)
    _register_error_handlers(app)
    _register_context_processors(app)

    logger.info("Flask app created (env=%s)", app.config.get("ENV", "unknown"))
    return app


def _resolve_config(config_name: str):
    from config import config_by_name
    return config_by_name.get(config_name, config_by_name["default"])


def _register_blueprints(app: Flask):
    from routes.auth_routes import auth_bp
    from routes.dashboard_routes import dashboard_bp
    from routes.upload_routes import upload_bp
    from routes.train_routes import train_bp
    from routes.compare_routes import compare_bp
    from routes.predict_routes import predict_bp
    from routes.history_routes import history_bp
    from routes.report_routes import report_bp
    from routes.settings_routes import settings_bp

    app.register_blueprint(auth_bp)
    app.register_blueprint(dashboard_bp)
    app.register_blueprint(upload_bp)
    app.register_blueprint(train_bp)
    app.register_blueprint(compare_bp)
    app.register_blueprint(predict_bp)
    app.register_blueprint(history_bp)
    app.register_blueprint(report_bp)
    app.register_blueprint(settings_bp)


def _register_error_handlers(app: Flask):
    """
    /api/* requests get JSON error bodies; everything else falls
    back to a rendered error page (Phase 5 will supply the actual
    error templates -- until then Flask's default HTML error page
    is used, which is a fine, honest degradation for a page route).
    """

    def wants_json() -> bool:
        return request.path.startswith("/api/") or request.accept_mimetypes["application/json"] >= \
            request.accept_mimetypes["text/html"]

    @app.errorhandler(400)
    def bad_request(err):
        if wants_json():
            return jsonify({"error": "Bad request.", "message": str(err)}), 400
        return err

    @app.errorhandler(401)
    def unauthorized(err):
        if wants_json():
            return jsonify({"error": "Authentication required."}), 401
        return err

    @app.errorhandler(403)
    def forbidden(err):
        if wants_json():
            return jsonify({"error": "You do not have permission to perform this action."}), 403
        return err

    @app.errorhandler(404)
    def not_found(err):
        if wants_json():
            return jsonify({"error": "Resource not found."}), 404
        return err

    @app.errorhandler(500)
    def server_error(err):
        logger.exception("Unhandled server error")
        if wants_json():
            return jsonify({"error": "Internal server error."}), 500
        return err


def _register_context_processors(app: Flask):
    """Makes a few constants available to every Jinja template without passing them explicitly."""

    @app.context_processor
    def inject_globals():
        return {
            "app_name": "AI-Powered Network IDS",
            "attack_classes": Config.ATTACK_CLASSES,
        }


# Module-level app instance for `flask run` / gunicorn discovery.
app = create_app()


if __name__ == "__main__":
    app.run(
        host="0.0.0.0",
        port=5001,
        debug=True,
        use_reloader=False
    )
