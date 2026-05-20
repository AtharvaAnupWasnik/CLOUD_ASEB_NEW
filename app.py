from flask import Flask, render_template, request, redirect, url_for, session, jsonify
import sqlite3
import bcrypt
import joblib
import numpy as np
import os
import json
from datetime import datetime, timedelta
import hashlib

app = Flask(__name__)
app.secret_key = os.urandom(24)
app.permanent_session_lifetime = timedelta(hours=2)

DB_PATH = 'database.db'
MODEL_PATH = 'model.pkl'

# ── Load or train model ──────────────────────────────────────────────────────
def load_model():
    if not os.path.exists(MODEL_PATH):
        print("model.pkl not found – training now...")
        import train_model
        train_model.train()
    return joblib.load(MODEL_PATH)

model_bundle = load_model()

# ── Database ─────────────────────────────────────────────────────────────────
def get_db():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn

def init_db():
    conn = get_db()
    c = conn.cursor()
    c.executescript('''
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT UNIQUE NOT NULL,
            email TEXT UNIQUE NOT NULL,
            password_hash TEXT NOT NULL,
            is_admin INTEGER DEFAULT 0,
            is_locked INTEGER DEFAULT 0,
            failed_attempts INTEGER DEFAULT 0,
            created_at TEXT DEFAULT (datetime('now')),
            last_login TEXT
        );

        CREATE TABLE IF NOT EXISTS login_attempts (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id INTEGER,
            username TEXT,
            ip_address TEXT,
            device_fingerprint TEXT,
            success INTEGER,
            risk_score REAL,
            risk_level TEXT,
            login_hour INTEGER,
            created_at TEXT DEFAULT (datetime('now')),
            FOREIGN KEY(user_id) REFERENCES users(id)
        );

        CREATE TABLE IF NOT EXISTS devices (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id INTEGER,
            fingerprint TEXT,
            user_agent TEXT,
            first_seen TEXT DEFAULT (datetime('now')),
            last_seen TEXT DEFAULT (datetime('now')),
            FOREIGN KEY(user_id) REFERENCES users(id)
        );
    ''')
    # Create default admin
    existing = c.execute("SELECT id FROM users WHERE username='admin'").fetchone()
    if not existing:
        pw = bcrypt.hashpw(b'admin123', bcrypt.gensalt()).decode()
        c.execute(
            "INSERT INTO users (username, email, password_hash, is_admin) VALUES (?,?,?,1)",
            ('admin', 'admin@fraud.local', pw)
        )
    conn.commit()
    conn.close()

# ── Fraud detection ───────────────────────────────────────────────────────────
def compute_risk_score(user, ip, device_fp, login_hour):
    rf = model_bundle['rf']
    iso = model_bundle['iso']
    scaler = model_bundle['scaler']

    failed_attempts = user['failed_attempts'] if user else 0

    # hours since last login
    if user and user['last_login']:
        last_login_dt = datetime.strptime(user['last_login'], '%Y-%m-%d %H:%M:%S')
        hours_since = (datetime.utcnow() - last_login_dt).total_seconds() / 3600
    else:
        hours_since = 24

    # IP change
    conn = get_db()
    prev_attempt = conn.execute(
        "SELECT ip_address, device_fingerprint FROM login_attempts WHERE user_id=? AND success=1 ORDER BY created_at DESC LIMIT 1",
        (user['id'],)
    ).fetchone() if user else None

    ip_changed = 0 if (prev_attempt and prev_attempt['ip_address'] == ip) else 1
    device_changed = 0 if (prev_attempt and prev_attempt['device_fingerprint'] == device_fp) else 1
    country_changed = 0  # simplified – no GeoIP in local demo
    conn.close()

    features = np.array([[failed_attempts, min(hours_since, 9999), ip_changed,
                          login_hour, device_changed, country_changed]])
    features_scaled = scaler.transform(features)

    rf_prob = rf.predict_proba(features_scaled)[0][1]  # probability of fraud
    iso_score = iso.decision_function(features_scaled)[0]   # negative = anomaly

    # Normalize iso score to 0-1 (lower iso_score = more anomalous)
    iso_normalized = max(0, min(1, (-iso_score + 0.5)))

    # Combined risk score 0–100
    risk_score = (rf_prob * 0.7 + iso_normalized * 0.3) * 100
    risk_score = round(min(100, max(0, risk_score)), 1)

    if risk_score < 30:
        level = 'low'
    elif risk_score < 60:
        level = 'medium'
    else:
        level = 'high'

    return risk_score, level

# ── Routes ────────────────────────────────────────────────────────────────────
@app.route('/')
def index():
    return render_template('index.html')

@app.route('/register', methods=['GET', 'POST'])
def register():
    if request.method == 'POST':
        data = request.get_json() or request.form
        username = data.get('username', '').strip()
        email = data.get('email', '').strip()
        password = data.get('password', '')

        if not username or not email or not password:
            return jsonify({'error': 'All fields required'}), 400
        if len(password) < 6:
            return jsonify({'error': 'Password must be at least 6 characters'}), 400

        pw_hash = bcrypt.hashpw(password.encode(), bcrypt.gensalt()).decode()
        conn = get_db()
        try:
            conn.execute(
                "INSERT INTO users (username, email, password_hash) VALUES (?,?,?)",
                (username, email, pw_hash)
            )
            conn.commit()
            conn.close()
            return jsonify({'success': True, 'message': 'Account created!'})
        except sqlite3.IntegrityError:
            conn.close()
            return jsonify({'error': 'Username or email already exists'}), 400

    return render_template('register.html')

@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        data = request.get_json() or request.form
        username = data.get('username', '').strip()
        password = data.get('password', '')
        device_fp = data.get('device_fingerprint', 'unknown')

        ip = request.remote_addr
        login_hour = datetime.utcnow().hour

        conn = get_db()
        user = conn.execute("SELECT * FROM users WHERE username=?", (username,)).fetchone()

        if not user:
            conn.execute(
                "INSERT INTO login_attempts (username, ip_address, device_fingerprint, success, risk_score, risk_level, login_hour) VALUES (?,?,?,0,50,'medium',?)",
                (username, ip, device_fp, login_hour)
            )
            conn.commit()
            conn.close()
            return jsonify({'error': 'Invalid credentials'}), 401

        if user['is_locked']:
            conn.close()
            return jsonify({'error': 'Account is locked. Contact admin.'}), 403

        # Allow admin and first-time users (cold start)
        if user['is_admin'] or not user['last_login']:
            risk_score, risk_level = 10, 'low'
        else:
            risk_score, risk_level = compute_risk_score(dict(user), ip, device_fp, login_hour)
        

        if not bcrypt.checkpw(password.encode(), user['password_hash'].encode()):
            new_fails = user['failed_attempts'] + 1
            locked = 1 if new_fails >= 5 else 0
            conn.execute(
                "UPDATE users SET failed_attempts=?, is_locked=? WHERE id=?",
                (new_fails, locked, user['id'])
            )
            conn.execute(
                "INSERT INTO login_attempts (user_id, username, ip_address, device_fingerprint, success, risk_score, risk_level, login_hour) VALUES (?,?,?,?,0,?,?,?)",
                (user['id'], username, ip, device_fp, risk_score, risk_level, login_hour)
            )
            conn.commit()
            conn.close()
            msg = 'Account locked after 5 failed attempts.' if locked else 'Invalid credentials'
            return jsonify({'error': msg}), 401

        # Password correct
        if risk_level == 'high':
            conn.execute(
                "INSERT INTO login_attempts (user_id, username, ip_address, device_fingerprint, success, risk_score, risk_level, login_hour) VALUES (?,?,?,?,0,?,?,?)",
                (user['id'], username, ip, device_fp, risk_score, risk_level, login_hour)
            )
            conn.commit()
            conn.close()
            return jsonify({'error': f'Login blocked – high fraud risk (score: {risk_score})', 'risk_score': risk_score, 'risk_level': risk_level}), 403

        # Success
        conn.execute("UPDATE users SET failed_attempts=0, last_login=datetime('now') WHERE id=?", (user['id'],))
        conn.execute(
            "INSERT INTO login_attempts (user_id, username, ip_address, device_fingerprint, success, risk_score, risk_level, login_hour) VALUES (?,?,?,?,1,?,?,?)",
            (user['id'], username, ip, device_fp, risk_score, risk_level, login_hour)
        )

        # Upsert device
        dev = conn.execute(
            "SELECT id FROM devices WHERE user_id=? AND fingerprint=?",
            (user['id'], device_fp)
        ).fetchone()
        ua = request.headers.get('User-Agent', '')
        if dev:
            conn.execute("UPDATE devices SET last_seen=datetime('now') WHERE id=?", (dev['id'],))
        else:
            conn.execute(
                "INSERT INTO devices (user_id, fingerprint, user_agent) VALUES (?,?,?)",
                (user['id'], device_fp, ua)
            )

        conn.commit()
        conn.close()

        session.permanent = True
        session['user_id'] = user['id']
        session['username'] = user['username']
        session['is_admin'] = bool(user['is_admin'])

        redirect_to = '/admin' if user['is_admin'] else '/dashboard'
        return jsonify({
            'success': True,
            'risk_score': risk_score,
            'risk_level': risk_level,
            'redirect': redirect_to
        })

    return render_template('login.html')

@app.route('/logout')
def logout():
    session.clear()
    return redirect(url_for('index'))

@app.route('/dashboard')
def dashboard():
    if 'user_id' not in session:
        return redirect(url_for('login'))
    return render_template('dashboard.html', username=session['username'])

@app.route('/admin')
def admin():
    if 'user_id' not in session or not session.get('is_admin'):
        return redirect(url_for('login'))
    return render_template('admin.html', username=session['username'])

# ── API endpoints ─────────────────────────────────────────────────────────────
@app.route('/api/dashboard')
def api_dashboard():
    if 'user_id' not in session:
        return jsonify({'error': 'Unauthorized'}), 401
    uid = session['user_id']
    conn = get_db()

    attempts = conn.execute(
        "SELECT * FROM login_attempts WHERE user_id=? ORDER BY created_at DESC LIMIT 20",
        (uid,)
    ).fetchall()

    last_login = conn.execute(
        "SELECT created_at, ip_address, device_fingerprint, risk_score FROM login_attempts WHERE user_id=? AND success=1 ORDER BY created_at DESC LIMIT 1",
        (uid,)
    ).fetchone()

    devices = conn.execute(
        "SELECT * FROM devices WHERE user_id=? ORDER BY last_seen DESC",
        (uid,)
    ).fetchall()

    risk_history = conn.execute(
        "SELECT risk_score, created_at FROM login_attempts WHERE user_id=? ORDER BY created_at DESC LIMIT 10",
        (uid,)
    ).fetchall()

    conn.close()
    return jsonify({
        'attempts': [dict(a) for a in attempts],
        'last_login': dict(last_login) if last_login else None,
        'devices': [dict(d) for d in devices],
        'risk_history': [dict(r) for r in risk_history]
    })

@app.route('/api/admin')
def api_admin():
    if not session.get('is_admin'):
        return jsonify({'error': 'Unauthorized'}), 401
    conn = get_db()

    # Failed logins per day (last 7 days)
    failed_by_day = conn.execute('''
        SELECT date(created_at) as day, COUNT(*) as count
        FROM login_attempts WHERE success=0
        AND created_at >= datetime('now', '-7 days')
        GROUP BY day ORDER BY day
    ''').fetchall()

    # Risk distribution
    risk_dist = conn.execute('''
        SELECT risk_level, COUNT(*) as count
        FROM login_attempts GROUP BY risk_level
    ''').fetchall()

    # Top risky users
    risky_users = conn.execute('''
        SELECT username, AVG(risk_score) as avg_risk, COUNT(*) as attempts,
               SUM(CASE WHEN success=0 THEN 1 ELSE 0 END) as failures
        FROM login_attempts
        GROUP BY username ORDER BY avg_risk DESC LIMIT 10
    ''').fetchall()

    # All users
    users = conn.execute(
        "SELECT id, username, email, is_locked, failed_attempts, last_login, created_at FROM users"
    ).fetchall()

    conn.close()
    return jsonify({
        'failed_by_day': [dict(r) for r in failed_by_day],
        'risk_dist': [dict(r) for r in risk_dist],
        'risky_users': [dict(r) for r in risky_users],
        'users': [dict(u) for u in users]
    })

@app.route('/api/admin/unlock/<int:user_id>', methods=['POST'])
def unlock_user(user_id):
    if not session.get('is_admin'):
        return jsonify({'error': 'Unauthorized'}), 401
    conn = get_db()
    conn.execute("UPDATE users SET is_locked=0, failed_attempts=0 WHERE id=?", (user_id,))
    conn.commit()
    conn.close()
    return jsonify({'success': True})

if __name__ == '__main__':
    init_db()
    app.run(host='0.0.0.0', port=5000, debug=True)