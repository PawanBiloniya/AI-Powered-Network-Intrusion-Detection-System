from flask import Blueprint, render_template, request, jsonify
from flask_login import login_required
from datetime import timezone
import pytz

from config import Config
from database import Prediction
from utils.decorators import api_login_required

history_bp = Blueprint("history", __name__)

# Permanent IST timezone
IST = pytz.timezone("Asia/Kolkata")


@history_bp.route("/history")
@login_required
def index():
    return render_template(
        "history.html",
        attack_classes=Config.ATTACK_CLASSES
    )


@history_bp.route("/api/predictions")
@api_login_required
def list_predictions():
    page = max(request.args.get("page", 1, type=int), 1)
    per_page = min(request.args.get("per_page", 25, type=int), 200)

    predicted_class = request.args.get("predicted_class")
    input_source = request.args.get("input_source")

    query = Prediction.query

    if predicted_class:
        query = query.filter(Prediction.predicted_class == predicted_class)

    if input_source:
        query = query.filter(Prediction.input_source == input_source)

    query = query.order_by(Prediction.created_at.desc())

    pagination = query.paginate(
        page=page,
        per_page=per_page,
        error_out=False
    )

    items = []

    for p in pagination.items:
        item = p.to_dict()

        # UTC → IST permanent conversion
        if p.created_at:
            item["created_at"] = (
                p.created_at.replace(tzinfo=timezone.utc)
                .astimezone(IST)
                .strftime("%d-%m-%Y %I:%M %p")
            )

        items.append(item)

    return jsonify({
        "items": items,
        "page": pagination.page,
        "per_page": pagination.per_page,
        "total_items": pagination.total,
        "total_pages": pagination.pages,
    })