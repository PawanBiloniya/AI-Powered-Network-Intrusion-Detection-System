-- ==========================================================
-- AI-Powered Network Intrusion Detection System
-- SQLite Database Schema (reference copy)
--
-- This file documents the schema in plain SQL for the project
-- report / ER diagram. The live schema is created and managed
-- by SQLAlchemy via database.py -- this file is kept in sync
-- for documentation and viva purposes and can also be run
-- directly with `sqlite3 ai_ids.db < docs/schema.sql` to inspect
-- the structure independent of the ORM.
-- ==========================================================

PRAGMA foreign_keys = ON;

-- ----------------------------------------------------------------
-- Table: users
-- ----------------------------------------------------------------
CREATE TABLE IF NOT EXISTS users (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    username        VARCHAR(80)  NOT NULL UNIQUE,
    email           VARCHAR(120) UNIQUE,
    password_hash   VARCHAR(255) NOT NULL,
    role            VARCHAR(20)  NOT NULL DEFAULT 'analyst',   -- admin | analyst
    is_active_flag  BOOLEAN      NOT NULL DEFAULT 1,
    created_at      DATETIME     NOT NULL DEFAULT CURRENT_TIMESTAMP,
    last_login      DATETIME
);

-- ----------------------------------------------------------------
-- Table: uploaded_files
-- ----------------------------------------------------------------
CREATE TABLE IF NOT EXISTS uploaded_files (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    filename        VARCHAR(255) NOT NULL,
    filepath        VARCHAR(500) NOT NULL,
    dataset_type    VARCHAR(50)  NOT NULL,       -- CICIoT2022 | CICIoT2023 | CICIoT2024 | CICIoT2025 | custom
    file_size_bytes INTEGER,
    row_count       INTEGER,
    column_count    INTEGER,
    status          VARCHAR(20)  NOT NULL DEFAULT 'uploaded',  -- uploaded|validated|invalid|processed
    error_message   TEXT,
    uploaded_by_id  INTEGER,
    uploaded_at     DATETIME     NOT NULL DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (uploaded_by_id) REFERENCES users (id) ON DELETE SET NULL
);

-- ----------------------------------------------------------------
-- Table: training_logs
-- ----------------------------------------------------------------
CREATE TABLE IF NOT EXISTS training_logs (
    id                  INTEGER PRIMARY KEY AUTOINCREMENT,
    model_key           VARCHAR(50)  NOT NULL,     -- e.g. transformer_xgboost
    model_display_name  VARCHAR(100) NOT NULL,
    dataset_version     VARCHAR(100),
    hyperparameters     TEXT,                      -- JSON
    started_at          DATETIME     NOT NULL DEFAULT CURRENT_TIMESTAMP,
    completed_at        DATETIME,
    training_time_sec   FLOAT,
    status              VARCHAR(20)  NOT NULL DEFAULT 'running', -- running|completed|failed
    error_message       TEXT,
    triggered_by_id     INTEGER,
    FOREIGN KEY (triggered_by_id) REFERENCES users (id) ON DELETE SET NULL
);

-- ----------------------------------------------------------------
-- Table: model_metrics  (1:1 with training_logs)
-- ----------------------------------------------------------------
CREATE TABLE IF NOT EXISTS model_metrics (
    id                  INTEGER PRIMARY KEY AUTOINCREMENT,
    training_log_id     INTEGER NOT NULL,
    accuracy            FLOAT,
    precision_score     FLOAT,
    recall_score        FLOAT,
    f1_score            FLOAT,
    roc_auc             FLOAT,
    confusion_matrix    TEXT,        -- JSON 2D array
    prediction_time_ms  FLOAT,
    is_best_model       BOOLEAN NOT NULL DEFAULT 0,
    evaluated_at        DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (training_log_id) REFERENCES training_logs (id) ON DELETE CASCADE
);

-- ----------------------------------------------------------------
-- Table: predictions
-- ----------------------------------------------------------------
CREATE TABLE IF NOT EXISTS predictions (
    id               INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id          INTEGER,
    input_source     VARCHAR(20) NOT NULL DEFAULT 'manual',  -- manual | batch_file
    source_filename  VARCHAR(255),
    input_features   TEXT,          -- JSON feature vector
    predicted_class  VARCHAR(50) NOT NULL,
    confidence       FLOAT,
    model_used       VARCHAR(50) NOT NULL,
    created_at       DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (user_id) REFERENCES users (id) ON DELETE SET NULL
);

-- ----------------------------------------------------------------
-- Table: reports
-- ----------------------------------------------------------------
CREATE TABLE IF NOT EXISTS reports (
    id               INTEGER PRIMARY KEY AUTOINCREMENT,
    report_type      VARCHAR(20) NOT NULL,   -- PDF | Excel | CSV
    report_category  VARCHAR(50) NOT NULL,   -- prediction | training | performance
    filename         VARCHAR(255) NOT NULL,
    filepath         VARCHAR(500) NOT NULL,
    generated_by_id  INTEGER,
    generated_at     DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
    related_ids      TEXT,        -- JSON list of related prediction/training_log ids
    FOREIGN KEY (generated_by_id) REFERENCES users (id) ON DELETE SET NULL
);

-- ----------------------------------------------------------------
-- Helpful indexes
-- ----------------------------------------------------------------
CREATE INDEX IF NOT EXISTS idx_predictions_created_at ON predictions (created_at);
CREATE INDEX IF NOT EXISTS idx_predictions_predicted_class ON predictions (predicted_class);
CREATE INDEX IF NOT EXISTS idx_training_logs_model_key ON training_logs (model_key);
CREATE INDEX IF NOT EXISTS idx_uploaded_files_dataset_type ON uploaded_files (dataset_type);
