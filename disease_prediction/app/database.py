import sqlite3
import hashlib
import os
import json

DB_PATH = os.path.join(os.path.dirname(__file__), 'medical_portal.db')

def init_db():
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    
    # Create users table
    c.execute('''
        CREATE TABLE IF NOT EXISTS users (
            username TEXT PRIMARY KEY,
            password TEXT NOT NULL,
            created_at DATETIME DEFAULT CURRENT_TIMESTAMP
        )
    ''')
    
    # Create patient records table
    c.execute('''
        CREATE TABLE IF NOT EXISTS patient_records (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            doctor_username TEXT,
            patient_name TEXT,
            disease_type TEXT,
            prediction_result TEXT,
            risk_level TEXT,
            probability REAL,
            clinical_data TEXT,
            timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY(doctor_username) REFERENCES users(username)
        )
    ''')
    
    # Try to add clinical_data column if upgrading from older version
    try:
        c.execute('ALTER TABLE patient_records ADD COLUMN clinical_data TEXT')
    except:
        pass
        
    conn.commit()
    conn.close()

def hash_password(password):
    return hashlib.sha256(password.encode()).hexdigest()

def create_user(username, password):
    try:
        conn = sqlite3.connect(DB_PATH)
        c = conn.cursor()
        c.execute('INSERT INTO users (username, password) VALUES (?, ?)', 
                  (username, hash_password(password)))
        conn.commit()
        conn.close()
        return True
    except sqlite3.IntegrityError:
        return False
    except Exception as e:
        print(f"Database error: {e}")
        return False

def verify_user(username, password):
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute('SELECT * FROM users WHERE username = ? AND password = ?', 
              (username, hash_password(password)))
    user = c.fetchone()
    conn.close()
    return user is not None

def add_record(doctor_username, patient_name, disease_type, prediction_result, risk_level, probability, clinical_data):
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute('''
        INSERT INTO patient_records 
        (doctor_username, patient_name, disease_type, prediction_result, risk_level, probability, clinical_data) 
        VALUES (?, ?, ?, ?, ?, ?, ?)
    ''', (doctor_username, patient_name, disease_type, prediction_result, risk_level, probability, json.dumps(clinical_data)))
    conn.commit()
    conn.close()

def get_records(doctor_username):
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute('''
        SELECT id, patient_name, disease_type, prediction_result, risk_level, probability, timestamp, clinical_data 
        FROM patient_records 
        WHERE doctor_username = ? 
        ORDER BY timestamp DESC
    ''', (doctor_username,))
    records = c.fetchall()
    conn.close()
    return records
