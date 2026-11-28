import matplotlib
matplotlib.use('Agg')  # Atur backend Agg di awal

from dotenv import load_dotenv
load_dotenv()

from flask import Flask, redirect, request, render_template, url_for, session, flash, get_flashed_messages, jsonify
import numpy as np
import pandas as pd
import pymysql
from pymysql.cursors import DictCursor
import pickle
import joblib
from sklearn.preprocessing import MinMaxScaler
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.optimizers import Adam
from datetime import datetime
from io import BytesIO
from werkzeug.utils import secure_filename
import os
from functools import wraps
import base64
import json
import glob
import secrets
from pathlib import Path

app = Flask(__name__)

app.secret_key = os.environ.get('SECRET_KEY', secrets.token_hex(32))

# Fungsi helper untuk koneksi database
def get_db_connection():
    return pymysql.connect(
        host=os.environ.get('DB_HOST', '127.0.0.1'),
        user=os.environ.get('DB_USER', 'root'),
        password=os.environ.get('DB_PASSWORD', ''),
        database=os.environ.get('DB_NAME', 'db_lstm'),
        charset='utf8mb4',
        cursorclass=DictCursor
    )

# Test database connection function
def test_db_connection():
    try:
        conn = get_db_connection()
        with conn.cursor() as cur:
            cur.execute("SELECT 1")
        conn.close()
        print("✅ Database connection successful")
        return True
    except Exception as e:
        print(f"❌ Database connection failed: {e}")
        return False

# Custom context processor to make url_for_all() available in templates
@app.context_processor
def utility_processor():
    def url_for_all():
        return [rule.endpoint for rule in app.url_map.iter_rules() 
                if rule.endpoint != 'static']
    return dict(url_for_all=url_for_all)

# Login required decorator
def login_required(f):
    @wraps(f)
    def decorated_function(*args, **kwargs):
        if 'username' not in session:
            flash('Please log in to access this page')
            return redirect(url_for('login'))
        return f(*args, **kwargs)
    return decorated_function

#-------Login---------#
@app.route('/')
def homepage():
    """Homepage publik"""
    return render_template('index.html')

@app.route('/admin/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        username = request.form['username'] 
        password = request.form['password']

        try:
            conn = get_db_connection()
            with conn.cursor() as cur:
                cur.execute('SELECT * FROM users WHERE username=%s and password=%s', (username, password))
                user = cur.fetchone()
            conn.close()

            if user:
                session['username'] = user['username']
                session['status'] = "Login"
                flash(f"Welcome, {user['username']}!")
                return redirect(url_for('dashboard'))
            else:
                flash("Username atau Password Salah")
                
        except Exception as e:
            flash("Terjadi kesalahan saat login. Silakan coba lagi.")
            print(f"Database error in login: {str(e)}")
            app.logger.error(f"Login error: {str(e)}")

    return render_template('admin/login.html')

@app.route('/logout')
def logout():
    session.clear()
    flash('You have been logged out')
    return redirect(url_for('login'))

# FUNCTION - Mendapatkan daftar kecamatan unik dengan support untuk simplified sessions
def get_unique_kecamatan_sessions():
    """
    UPDATED: Include simplified sessions dalam scan dengan prioritas baru
    """
    results_path = 'results/'
    
    if not os.path.exists(results_path):
        print(f"Warning: Results path {results_path} does not exist")
        return []
    
    # Scan semua jenis session files
    simplified_files = glob.glob(f"{results_path}*_simplified_session.json")
    academic_files = glob.glob(f"{results_path}*_academic_training_session.json")
    regular_files = glob.glob(f"{results_path}*_training_session.json")
    
    print(f"DEBUG: Found {len(simplified_files)} simplified, {len(academic_files)} academic, {len(regular_files)} regular files")
    
    # Dictionary untuk menyimpan kecamatan unik berdasarkan kode dasar
    unique_kecamatan = {}
    
    def extract_kecamatan_code(filename):
        """Extract clean kecamatan code dari filename"""
        filename = Path(filename).stem
        
        # Remove suffixes
        if filename.endswith('_simplified_session'):
            return filename.replace('_simplified_session', '')
        elif filename.endswith('_academic_training_session'):
            return filename.replace('_academic_training_session', '')
        elif filename.endswith('_training_session'):
            return filename.replace('_training_session', '')
        else:
            return filename
    
    def get_clean_kecamatan_name(kecamatan_code):
        """Get clean kecamatan name dengan prefix Puskesmas"""
        clean_name = kecamatan_code.replace('_', ' ').title()
        return f"Puskesmas {clean_name}"
    
    # PRIORITAS BARU: Simplified > Academic > Regular
    # Process simplified files dulu (prioritas tertinggi)
    for file_path in simplified_files:
        try:
            kecamatan_code = extract_kecamatan_code(file_path)
            kecamatan_name = get_clean_kecamatan_name(kecamatan_code)
            
            unique_kecamatan[kecamatan_code] = {
                'code': kecamatan_code,
                'name': kecamatan_name,
                'file_path': file_path,
                'type': 'simplified',
                'priority': 1
            }
            print(f"DEBUG: Added simplified - Code: {kecamatan_code}, Name: {kecamatan_name}")
            
        except Exception as e:
            print(f"ERROR: Processing simplified file {file_path}: {e}")
            continue
    
    # Process academic files (prioritas kedua, hanya jika belum ada simplified)
    for file_path in academic_files:
        try:
            kecamatan_code = extract_kecamatan_code(file_path)
            kecamatan_name = get_clean_kecamatan_name(kecamatan_code)
            
            if kecamatan_code not in unique_kecamatan:
                unique_kecamatan[kecamatan_code] = {
                    'code': kecamatan_code,
                    'name': kecamatan_name,
                    'file_path': file_path,
                    'type': 'academic',
                    'priority': 2
                }
                print(f"DEBUG: Added academic - Code: {kecamatan_code}, Name: {kecamatan_name}")
            else:
                print(f"DEBUG: Skipped academic {kecamatan_name} (simplified version exists)")
            
        except Exception as e:
            print(f"ERROR: Processing academic file {file_path}: {e}")
            continue
    
    # Process regular files (prioritas terakhir)
    for file_path in regular_files:
        try:
            kecamatan_code = extract_kecamatan_code(file_path)
            kecamatan_name = get_clean_kecamatan_name(kecamatan_code)
            
            if kecamatan_code not in unique_kecamatan:
                unique_kecamatan[kecamatan_code] = {
                    'code': kecamatan_code,
                    'name': kecamatan_name,
                    'file_path': file_path,
                    'type': 'regular',
                    'priority': 3
                }
                print(f"DEBUG: Added regular - Code: {kecamatan_code}, Name: {kecamatan_name}")
            else:
                print(f"DEBUG: Skipped regular {kecamatan_name} (higher priority version exists)")
                
        except Exception as e:
            print(f"ERROR: Processing regular file {file_path}: {e}")
            continue
    
    # Convert ke list dan sort berdasarkan nama
    kecamatan_list = list(unique_kecamatan.values())
    kecamatan_list = sorted(kecamatan_list, key=lambda x: x['name'])
    
    print(f"DEBUG: Final unique kecamatan count: {len(kecamatan_list)}")
    for item in kecamatan_list:
        print(f"  - {item['name']} (Code: {item['code']}, Type: {item['type']})")
    
    return kecamatan_list

def get_dashboard_stats():
    """
    UPDATED: Dashboard stats dengan support untuk simplified sessions
    """
    try:
        kecamatan_list = get_unique_kecamatan_sessions()
        
        total_kecamatan = len(kecamatan_list)
        
        # Count models yang ada
        model_files = glob.glob('models/*_lstm_model.h5')
        unique_models = set()
        for model_path in model_files:
            filename = Path(model_path).stem
            kecamatan_code = filename.replace('_lstm_model', '')
            unique_models.add(kecamatan_code)
        trained_models = len(unique_models)
        
        # Calculate average RMSE with support for all session types
        total_rmse = 0
        valid_rmse_count = 0
        
        for kecamatan_item in kecamatan_list:
            try:
                with open(kecamatan_item['file_path'], 'r') as f:
                    session_data = json.load(f)
                
                # Handle different session types
                if kecamatan_item['type'] == 'simplified':
                    rmse = session_data.get('training_results', {}).get('rmse_score', 0)
                elif kecamatan_item['type'] == 'academic':
                    rmse = session_data.get('evaluation_documentation', {}).get('primary_metric', {}).get('rmse', 0)
                else:  # regular
                    rmse = session_data.get('evaluation_metrics', {}).get('rmse', 0)
                
                if rmse and rmse > 0:
                    total_rmse += float(rmse)
                    valid_rmse_count += 1
                    
            except Exception as e:
                print(f"Error processing session {kecamatan_item['file_path']}: {e}")
                continue
        
        avg_rmse = total_rmse / valid_rmse_count if valid_rmse_count > 0 else 0
        
        return {
            'total_kecamatan': total_kecamatan,
            'trained_models': trained_models,
            'avg_rmse': avg_rmse,
            'total_sessions': total_kecamatan
        }
        
    except Exception as e:
        print(f"Error getting dashboard stats: {e}")
        return {
            'total_kecamatan': 0,
            'trained_models': 0,
            'avg_rmse': 0,
            'total_sessions': 0
        }

def get_training_status():
    """
    UPDATED: Training status dengan support untuk simplified sessions
    """
    try:
        kecamatan_list = get_unique_kecamatan_sessions()
        training_status = []
        
        for kecamatan_item in kecamatan_list:
            try:
                with open(kecamatan_item['file_path'], 'r') as f:
                    session_data = json.load(f)
                
                # Handle different session types
                if kecamatan_item['type'] == 'simplified':
                    rmse = session_data.get('training_results', {}).get('rmse_score', 0)
                    timestamp = session_data.get('metadata', {}).get('training_timestamp', 'Unknown')
                elif kecamatan_item['type'] == 'academic':
                    rmse = session_data.get('evaluation_documentation', {}).get('primary_metric', {}).get('rmse', 0)
                    timestamp = session_data.get('metadata', {}).get('training_timestamp', 'Unknown')
                else:  # regular
                    rmse = session_data.get('evaluation_metrics', {}).get('rmse', 0)
                    timestamp = session_data.get('timestamp', 'Unknown')
                
                # Determine excellence level
                if rmse <= 0.001:
                    excellence = "Excellent"
                elif rmse <= 0.01:
                    excellence = "Very Good"
                elif rmse <= 0.1:
                    excellence = "Good"
                elif rmse <= 1.0:
                    excellence = "Fair"
                else:
                    excellence = "Poor"
                
                # Check if model file exists
                model_path = f'models/{kecamatan_item["code"]}_lstm_model.h5'
                has_model = os.path.exists(model_path)
                
                training_status.append({
                    'kecamatan': kecamatan_item['name'],
                    'rmse': float(rmse) if rmse else 0,
                    'excellence': excellence,
                    'last_updated': timestamp,
                    'has_model': has_model
                })
                
            except Exception as e:
                print(f"Error processing {kecamatan_item['file_path']}: {e}")
                continue
        
        # Sort by RMSE
        training_status = sorted(training_status, key=lambda x: x['rmse'])
        return training_status
        
    except Exception as e:
        print(f"Error getting training status: {e}")
        return []

#-------Dashboard---------#
@app.route('/dashboard')
@login_required
def dashboard():
    """Dashboard dengan data dari training sessions"""
    try:
        # Get stats
        dashboard_stats = get_dashboard_stats()
        training_status = get_training_status()
        
        return render_template('dashboard/index.html', 
                             dashboard_stats=dashboard_stats,
                             training_status=training_status)
        
    except Exception as e:
        print(f"Dashboard error: {e}")
        flash('Error loading dashboard data', 'danger')
        return render_template('dashboard/index.html', 
                             dashboard_stats={'total_kecamatan': 0, 'trained_models': 0, 'avg_rmse': 0, 'total_sessions': 0},
                             training_status=[])

#-------USER CRUD---------#
@app.route('/users')
def users():
    if 'status' in session and session['status'] == "Login":
        title = 'Users'
        conn = get_db_connection()
        with conn.cursor() as cur:
            cur.execute('SELECT * FROM users')
            users = cur.fetchall()
        conn.close()

        return render_template('users/index.html', title=title, users=users)
    else:
        title = 'Belum Login'
        return render_template('auth/login.html', values=title)

@app.route('/users/add', methods=['POST'])
def users_add():
    if 'status' in session and session['status'] == "Login":
        if request.method == 'POST':
            nama_user = request.form['nama_user']
            username = request.form['username']
            password = request.form['password']

            conn = get_db_connection()
            with conn.cursor() as cur:
                cur.execute('SELECT * FROM users WHERE username = %s', (username,))
                existing_user = cur.fetchone()
                
                if existing_user:
                    flash('Username already exists. Please choose another username.', 'danger')
                else:
                    cur.execute('INSERT INTO users (nama_user, username, password) VALUES (%s, %s, %s)', 
                              (nama_user, username, password))
                    conn.commit()
                    flash('User added successfully!', 'success')
            conn.close()
        
        return redirect(url_for('users'))
    else:
        return redirect(url_for('login'))

@app.route('/users/update', methods=['POST'])
def users_update():
    if 'status' in session and session['status'] == "Login":
        if request.method == 'POST':
            user_id = request.form['id']
            nama_user = request.form['nama_user']
            username = request.form['username']
            password = request.form['password']
            
            conn = get_db_connection()
            with conn.cursor() as cur:
                cur.execute('SELECT * FROM users WHERE username = %s AND id_user != %s', (username, user_id))
                existing_user = cur.fetchone()
                
                if existing_user:
                    flash('Username already exists. Please choose another username.', 'danger')
                else:
                    if password:
                        cur.execute('UPDATE users SET nama_user = %s, username = %s, password = %s WHERE id_user = %s',
                                  (nama_user, username, password, user_id))
                    else:
                        cur.execute('UPDATE users SET nama_user = %s, username = %s WHERE id_user = %s',
                                  (nama_user, username, user_id))
                    
                    conn.commit()
                    flash('User updated successfully!', 'success')
            conn.close()
        
        return redirect(url_for('users'))
    else:
        return redirect(url_for('login'))

@app.route('/users/delete', methods=['POST'])
def users_delete():
    if 'status' in session and session['status'] == "Login":
        if request.method == 'POST':
            user_id = request.form['id']
            
            conn = get_db_connection()
            with conn.cursor() as cur:
                cur.execute('SELECT username FROM users WHERE id_user = %s', (user_id,))
                user = cur.fetchone()
                
                if user and user['username'] == session['username']:
                    flash('You cannot delete your own account while logged in.', 'danger')
                else:
                    cur.execute('DELETE FROM users WHERE id_user = %s', (user_id,))
                    conn.commit()
                    flash('User deleted successfully!', 'success')
            conn.close()
        
        return redirect(url_for('users'))
    else:
        return redirect(url_for('login'))

#-------Dataset---------#
@app.route('/dataset')
@login_required
def dataset():
    conn = get_db_connection()
    with conn.cursor() as cur:
        cur.execute('SELECT * FROM tb_dataset')
        datasets = cur.fetchall()
        
        # Ambil daftar kecamatan unik
        cur.execute('SELECT DISTINCT kecamatan FROM tb_dataset')
        kecamatan_list = [row['kecamatan'] for row in cur.fetchall()]
    conn.close()
    return render_template('dataset/index.html', datasets=datasets, kecamatan_list=kecamatan_list)

# Upload dataset (menambahkan data baru ke tb_dataset)
@app.route('/dataset/upload', methods=['GET', 'POST'])
@login_required
def dataset_upload():
    if request.method == 'POST':
        if 'file' not in request.files:
            flash('No file part', 'danger')
            return redirect(url_for('dataset_upload'))
        
        file = request.files['file']
        if file.filename == '':
            flash('No selected file', 'danger')
            return redirect(url_for('dataset_upload'))
        
        if file and file.filename.endswith('.csv'):
            filename = secure_filename(file.filename)
            kecamatan = filename.replace('.csv', '')  # Ambil nama kecamatan dari nama file
            file_path = os.path.join('uploads', filename)
            os.makedirs(os.path.dirname(file_path), exist_ok=True)
            file.save(file_path)

            # Baca file CSV dan konversi tanggal
            df = pd.read_csv(file_path)
            df['Tanggal Distribusi'] = pd.to_datetime(df['Tanggal Distribusi'], format='%m/%d/%Y').dt.strftime('%Y-%m-%d')
            df['Ex Date'] = pd.to_datetime(df['Ex Date'], format='%m/%d/%Y').dt.strftime('%Y-%m-%d')
            
            conn = get_db_connection()
            with conn.cursor() as cur:
                for _, row in df.iterrows():
                    cur.execute(
                        'INSERT INTO tb_dataset (kecamatan, no_batch, satuan_obat, tanggal_distribusi, ex_date, permintaan) VALUES (%s, %s, %s, %s, %s, %s)',
                        (kecamatan, row['No. Batch'], row['Satuan Obat'], row['Tanggal Distribusi'], row['Ex Date'], row['Permintaan'])
                    )
                conn.commit()
            conn.close()
            flash('Dataset uploaded and saved successfully!', 'success')
            return redirect(url_for('dataset'))
    
    return render_template('dataset/upload.html')

#-------History Pelatihan (UPDATED FOR SIMPLIFIED + ALL KECAMATAN VIEW)---------#
@app.route('/history_pelatihan', methods=['GET', 'POST'])
@login_required
def history_pelatihan():
    """
    UPDATED VERSION: History pelatihan dengan support untuk simplified training dan fitur "Semua Kecamatan"
    """
    print("=== HISTORY PELATIHAN - UPDATED VERSION ===")
    
    # Get unique kecamatan list
    kecamatan_list = get_unique_kecamatan_sessions()
    
    # Debug info
    print(f"Total unique kecamatan loaded: {len(kecamatan_list)}")
    
    selected_kecamatan = None
    session_data = None
    visualizations = {}
    prediction_table_data = None
    
    if request.method == 'POST':
        selected_kecamatan = request.form.get('kecamatan')
        print(f"User selected kecamatan: {selected_kecamatan}")
        
        # Handle "Semua Kecamatan" option
        if selected_kecamatan == 'semua_kecamatan':
            print("Processing ALL KECAMATAN view - showing individual graphs for each")
            
            results_path = 'results/'
            
            # Collect data dari semua kecamatan untuk ditampilkan individual
            all_kecamatan_data = []
            
            for kecamatan_item in kecamatan_list:
                try:
                    with open(kecamatan_item['file_path'], 'r') as f:
                        kec_session_data = json.load(f)
                    
                    session_type = kecamatan_item['type']
                    
                    # Extract data berdasarkan tipe session
                    if session_type == 'simplified':
                        rmse = kec_session_data.get('training_results', {}).get('rmse_score', 0)
                        records = kec_session_data.get('data_info', {}).get('total_records', 0)
                        timestamp = kec_session_data.get('metadata', {}).get('training_timestamp', 'Unknown')
                    elif session_type == 'academic':
                        rmse = kec_session_data.get('evaluation_documentation', {}).get('primary_metric', {}).get('rmse', 0)
                        records = kec_session_data.get('data_analysis', {}).get('total_records', 0)
                        timestamp = kec_session_data.get('metadata', {}).get('training_timestamp', 'Unknown')
                    else:  # regular
                        rmse = kec_session_data.get('evaluation_metrics', {}).get('rmse', 0)
                        records = kec_session_data.get('data_analysis', {}).get('total_records', 0)
                        timestamp = kec_session_data.get('timestamp', 'Unknown')
                    
                    # Load individual visualizations untuk setiap kecamatan
                    individual_viz = {}
                    if session_type == 'simplified':
                        viz_files = {
                            'predictions': f"{results_path}Puskesmas_{kecamatan_item['code']}_simple_comparison.png"
                        }
                    elif session_type == 'academic':
                        viz_files = {
                            'predictions': f"{results_path}{kecamatan_item['code']}_comprehensive_analysis.png"
                        }
                    else:  # regular
                        viz_files = {
                            'predictions': f"{results_path}{kecamatan_item['code']}_predictions.png"
                        }
                    
                    # Load visualization jika ada
                    for viz_type, viz_path in viz_files.items():
                        if os.path.exists(viz_path):
                            try:
                                with open(viz_path, 'rb') as img_file:
                                    img_data = img_file.read()
                                    individual_viz[viz_type] = base64.b64encode(img_data).decode('utf-8')
                            except Exception as img_error:
                                print(f"Error loading image {viz_path}: {img_error}")
                    
                    # Add data bahkan jika RMSE 0 atau visualization missing (FIXED)
                    all_kecamatan_data.append({
                        'kecamatan_name': kecamatan_item['name'],
                        'kecamatan_code': kecamatan_item['code'],
                        'rmse': float(rmse) if rmse else 0.0,
                        'records': int(records) if records else 0,
                        'timestamp': timestamp,
                        'type': session_type,
                        'visualizations': individual_viz,
                        'session_data': kec_session_data,
                        'has_data': True if (rmse and rmse > 0) else False
                    })
                
                except Exception as e:
                    print(f"Error processing {kecamatan_item['file_path']}: {e}")
                    continue
            
            if all_kecamatan_data:
                # Sort by RMSE (valid data first, then invalid)
                all_kecamatan_data = sorted(all_kecamatan_data, key=lambda x: (not x['has_data'], x['rmse']))
                
                # Create summary data untuk header cards
                valid_data = [item for item in all_kecamatan_data if item['has_data']]
                total_kecamatan = len(all_kecamatan_data)
                total_valid = len(valid_data)
                avg_rmse = sum(item['rmse'] for item in valid_data) / total_valid if total_valid > 0 else 0
                total_records = sum(item['records'] for item in all_kecamatan_data)
                
                session_data = {
                    'all_kecamatan_mode': True,
                    'summary': {
                        'total_kecamatan': total_kecamatan,
                        'total_valid': total_valid,
                        'avg_rmse': avg_rmse,
                        'total_records': total_records
                    },
                    'individual_data': all_kecamatan_data,
                    'metadata': {
                        'kecamatan': f'Semua Kecamatan ({total_kecamatan} kecamatan)',
                        'training_timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S')
                    }
                }
                
                flash(f'Menampilkan hasil training untuk {total_kecamatan} kecamatan ({total_valid} valid)', 'success')
            else:
                flash('Tidak ada data training yang ditemukan', 'danger')
                session_data = None
        
        elif selected_kecamatan:
            # Handle individual kecamatan selection
            results_path = 'results/'
            simplified_session_file = f"{results_path}{selected_kecamatan}_simplified_session.json"
            academic_session_file = f"{results_path}{selected_kecamatan}_academic_training_session.json"
            regular_session_file = f"{results_path}{selected_kecamatan}_training_session.json"
            
            session_file = None
            session_type = None
            
            # PRIORITAS: Simplified > Academic > Regular
            if os.path.exists(simplified_session_file):
                session_file = simplified_session_file
                session_type = 'simplified'
                print(f"Loading simplified session: {session_file}")
            elif os.path.exists(academic_session_file):
                session_file = academic_session_file
                session_type = 'academic'
                print(f"Loading academic session: {session_file}")
            elif os.path.exists(regular_session_file):
                session_file = regular_session_file
                session_type = 'regular'
                print(f"Loading regular session: {session_file}")
            else:
                flash(f'File training session tidak ditemukan untuk {selected_kecamatan}', 'danger')
                print(f"No session file found for {selected_kecamatan}")
            
            if session_file:
                try:
                    # Load session data
                    with open(session_file, 'r') as f:
                        session_data = json.load(f)
                    print(f"Session data loaded successfully (type: {session_type})")
                    
                    # Load visualizations berdasarkan tipe session
                    if session_type == 'simplified':
                        # SIMPLIFIED: Hanya load visualization yang essential
                        viz_files = {
                            'analysis': f"{results_path}Puskesmas_{selected_kecamatan}_simple_analysis.png",
                            'predictions': f"{results_path}Puskesmas_{selected_kecamatan}_simple_comparison.png",
                            'training_history': f"{results_path}Puskesmas_{selected_kecamatan}_simple_training.png"
                        }
                    elif session_type == 'academic':
                        # ACADEMIC: Load comprehensive (backward compatibility)
                        viz_files = {
                            'analysis': f"{results_path}{selected_kecamatan}_enhanced_analysis.png",
                            'predictions': f"{results_path}{selected_kecamatan}_comprehensive_analysis.png", 
                            'training_history': f"{results_path}{selected_kecamatan}_training_history_enhanced.png"
                        }
                    else:  # regular
                        # REGULAR: Load basic
                        viz_files = {
                            'analysis': f"{results_path}{selected_kecamatan}_analysis.png",
                            'predictions': f"{results_path}{selected_kecamatan}_predictions.png", 
                            'training_history': f"{results_path}{selected_kecamatan}_training_history.png"
                        }
                    
                    # Load visualizations yang tersedia
                    for viz_type, viz_path in viz_files.items():
                        if os.path.exists(viz_path):
                            try:
                                with open(viz_path, 'rb') as img_file:
                                    img_data = img_file.read()
                                    visualizations[viz_type] = base64.b64encode(img_data).decode('utf-8')
                                print(f"Loaded visualization: {viz_type}")
                            except Exception as img_error:
                                print(f"Error loading image {viz_path}: {img_error}")
                    
                    # Load prediction table berdasarkan tipe
                    if session_type == 'simplified':
                        # SIMPLIFIED: Load simple prediction table
                        prediction_csv_path = f"{results_path}Puskesmas_{selected_kecamatan}_simple_predictions.csv"
                        if os.path.exists(prediction_csv_path):
                            try:
                                prediction_df = pd.read_csv(prediction_csv_path)
                                # Hanya ambil 10 baris pertama untuk simplified view
                                prediction_table_data = prediction_df.head(10).round(4).to_dict('records')
                                print(f"Loaded simplified prediction table: {len(prediction_table_data)} rows")
                            except Exception as csv_error:
                                print(f"Error loading simplified prediction CSV: {csv_error}")
                    
                    elif session_type == 'academic':
                        # ACADEMIC: Load detailed prediction table (backward compatibility)
                        prediction_csv_path = f"{results_path}{selected_kecamatan}_detailed_predictions.csv"
                        if os.path.exists(prediction_csv_path):
                            try:
                                prediction_df = pd.read_csv(prediction_csv_path)
                                prediction_table_data = prediction_df.head(20).round(4).to_dict('records')
                                print(f"Loaded academic prediction table: {len(prediction_table_data)} rows")
                            except Exception as csv_error:
                                print(f"Error loading academic prediction CSV: {csv_error}")
                    
                    # Success message
                    kecamatan_display = selected_kecamatan.replace("_", " ").title()
                    flash(f'Data training berhasil dimuat untuk Puskesmas {kecamatan_display}', 'success')
                    
                except Exception as load_error:
                    print(f"Error loading session data: {load_error}")
                    flash(f'Error loading training data: {str(load_error)}', 'danger')
    
    return render_template('history_pelatihan/index.html', 
                         kecamatan_list=kecamatan_list,
                         selected_kecamatan=selected_kecamatan,
                         session_data=session_data,
                         visualizations=visualizations,
                         prediction_table_data=prediction_table_data)

@app.route('/get_training_summary')
@login_required  
def get_training_summary():
    """
    UPDATED: API endpoint untuk training summary dengan support simplified format
    """
    kecamatan_list = get_unique_kecamatan_sessions()
    summary_data = []
    
    for kecamatan_item in kecamatan_list:
        try:
            with open(kecamatan_item['file_path'], 'r') as f:
                data = json.load(f)
            
            # Handle different session types
            session_type = kecamatan_item['type']
            
            if session_type == 'simplified':
                # SIMPLIFIED format
                kecamatan = data.get('metadata', {}).get('kecamatan', kecamatan_item['name'])
                timestamp = data.get('metadata', {}).get('training_timestamp', 'Unknown')
                rmse = data.get('training_results', {}).get('rmse_score', 0)
                
            elif session_type == 'academic':
                # ACADEMIC format (backward compatibility)
                kecamatan = data.get('metadata', {}).get('kecamatan', kecamatan_item['name'])
                timestamp = data.get('metadata', {}).get('training_timestamp', 'Unknown')
                rmse = data.get('evaluation_documentation', {}).get('primary_metric', {}).get('rmse', 0)
                
            else:  # regular
                # REGULAR format (backward compatibility)
                kecamatan = data.get('kecamatan', kecamatan_item['name'])
                timestamp = data.get('timestamp', 'Unknown')
                rmse = data.get('evaluation_metrics', {}).get('rmse', 0)
            
            summary_data.append({
                'kecamatan': kecamatan_item['name'],
                'kecamatan_code': kecamatan_item['code'],
                'timestamp': timestamp,
                'rmse': round(float(rmse), 6) if rmse else 0,
                'status': 'Completed',
                'type': session_type.title()
            })
            
        except Exception as e:
            print(f"Error loading summary from {kecamatan_item['file_path']}: {e}")
            summary_data.append({
                'kecamatan': kecamatan_item['name'],
                'kecamatan_code': kecamatan_item['code'],
                'timestamp': 'Error',
                'rmse': 0,
                'status': 'Error',
                'type': kecamatan_item['type'].title()
            })
    
    # Sort by RMSE (errors last)
    summary_data = sorted(summary_data, key=lambda x: (x['status'] == 'Error', x['rmse']))
    
    return jsonify({
        'success': True,
        'data': summary_data,
        'total_unique': len(summary_data),
        'last_updated': datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    })

#-------Prediksi (UPDATED - Multiple Months Range)---------#
@app.route('/prediksi', methods=['GET', 'POST'])
@login_required
def prediksi():
    # Ambil daftar model unik berdasarkan kecamatan
    model_files = glob.glob('models/*_lstm_model.h5')
    unique_models = {}
    
    for model_path in model_files:
        filename = Path(model_path).stem
        kecamatan_code = filename.replace('_lstm_model', '')
        kecamatan_name = f"Puskesmas {kecamatan_code.replace('_', ' ').title()}"
        
        # Ensure uniqueness
        if kecamatan_code not in unique_models:
            unique_models[kecamatan_code] = {
                'code': kecamatan_code,
                'name': kecamatan_name,
                'path': model_path
            }
    
    # Convert ke sorted list
    available_models = sorted(unique_models.values(), key=lambda x: x['name'])
    
    prediction_result = None
    
    if request.method == 'POST':
        selected_model = request.form.get('model_kecamatan')
        prediction_range = int(request.form.get('prediction_range', 1))
        
        try:
            # Ambil input data (12 bulan)
            input_data = []
            for i in range(12):
                demand_value = float(request.form.get(f'demand_{i+1}', 0))
                input_data.append([demand_value])
            
            # Load model dan scaler
            model_path = f'models/{selected_model}_lstm_model.h5'
            scaler_path = f'models/{selected_model}_scaler.pkl'
            
            if not os.path.exists(model_path) or not os.path.exists(scaler_path):
                flash('Model atau scaler tidak ditemukan!', 'danger')
                return render_template('prediksi/index.html', available_models=available_models)
            
            # Load model
            try:
                model = load_model(model_path, compile=False)
                print(f"Model loaded successfully: {model_path}")
                
                # Re-compile if needed
                try:
                    model.compile(optimizer=Adam(), loss='mse', metrics=['mse'])
                except:
                    print("Model compile failed, proceeding without compile")
                    pass
                
            except Exception as model_error:
                print(f"Model loading error: {model_error}")
                flash(f'Error loading model: {str(model_error)}', 'danger')
                return render_template('prediksi/index.html', available_models=available_models)

            # Load scaler
            try:
                with open(scaler_path, 'rb') as f:
                    scaler = pickle.load(f)
                print(f"Scaler loaded successfully: {scaler_path}")
            except Exception as scaler_error:
                print(f"Scaler loading error: {scaler_error}")
                flash(f'Error loading scaler: {str(scaler_error)}', 'danger')
                return render_template('prediksi/index.html', available_models=available_models)
            
            # Multiple predictions for the specified range
            predictions = []
            current_input = np.array(input_data)
            
            for month in range(prediction_range):
                # Prediction process
                input_scaled = scaler.transform(current_input)
                input_reshaped = input_scaled.reshape(1, 12, 1)
                
                try:
                    prediction_scaled = model.predict(input_reshaped, verbose=0)
                    prediction = scaler.inverse_transform(prediction_scaled)[0][0]
                    prediction = max(0, prediction)  # Ensure non-negative
                    predictions.append(prediction)
                    
                    # Update input for next prediction (rolling window)
                    current_input = np.roll(current_input, -1, axis=0)
                    current_input[-1] = [prediction]
                    
                except Exception as prediction_error:
                    print(f"Prediction error at month {month+1}: {prediction_error}")
                    flash(f'Error during prediction: {str(prediction_error)}', 'danger')
                    return render_template('prediksi/index.html', available_models=available_models)
            
            # Format hasil
            kecamatan_display = f"Puskesmas {selected_model.replace('_', ' ').title()}"
            
            if prediction_range == 1:
                # Single month prediction (original format)
                prediction_result = {
                    'prediction_type': 'single',
                    'kecamatan': kecamatan_display,
                    'predicted_demand': round(predictions[0], 2),
                    'months_predicted': prediction_range,
                    'input_data': [x[0] for x in input_data],
                    'confidence': 'Berdasarkan model LSTM yang telah dilatih',
                    'interpretation': get_prediction_interpretation(predictions[0])
                }
            else:
                # Multiple months prediction
                monthly_predictions = []
                cumulative = 0
                
                for i, pred in enumerate(predictions):
                    cumulative += pred
                    monthly_predictions.append({
                        'month': i + 1,
                        'value': pred,
                        'interpretation': get_prediction_interpretation(pred),
                        'cumulative': cumulative
                    })
                
                prediction_result = {
                    'prediction_type': 'multiple',
                    'kecamatan': kecamatan_display,
                    'months_predicted': prediction_range,
                    'monthly_predictions': monthly_predictions,
                    'total_predicted': round(sum(predictions), 2),
                    'average_per_month': round(sum(predictions) / len(predictions), 2),
                    'max_predicted': round(max(predictions), 2),
                    'min_predicted': round(min(predictions), 2),
                    'input_data': [x[0] for x in input_data],
                    'confidence': 'Berdasarkan model LSTM dengan prediksi bergulir'
                }
            
            flash(f'Prediksi {prediction_range} bulan berhasil untuk {kecamatan_display}!', 'success')
            
        except ValueError as e:
            flash('Input data tidak valid. Pastikan semua field diisi dengan angka.', 'danger')
        except Exception as e:
            flash(f'Error dalam prediksi: {str(e)}', 'danger')
    
    return render_template('prediksi/index.html', 
                         available_models=available_models,
                         prediction_result=prediction_result)

def get_prediction_interpretation(prediction):
    """Memberikan interpretasi hasil prediksi"""
    if prediction <= 0:
        return "Tidak ada permintaan diprediksi"
    elif prediction <= 2:
        return "Permintaan rendah"
    elif prediction <= 5:
        return "Permintaan sedang"
    else:
        return "Permintaan tinggi"

#-------Halaman Tentang---------#
@app.route('/tentang')
@login_required
def tentang():
    """Halaman informasi tentang penelitian LSTM"""
    return render_template('tentang/index.html')

#-------API Routes (UPDATED)---------#
@app.route('/api/models_summary')
@login_required
def api_models_summary():
    """UPDATED API endpoint dengan unique counting"""
    try:
        # Count unique models
        model_files = glob.glob('models/*_lstm_model.h5')
        unique_models = set()
        for model_path in model_files:
            filename = Path(model_path).stem
            kecamatan_code = filename.replace('_lstm_model', '')
            unique_models.add(kecamatan_code)
        
        # Count unique sessions
        kecamatan_list = get_unique_kecamatan_sessions()
        simplified_count = sum(1 for item in kecamatan_list if item['type'] == 'simplified')
        academic_count = sum(1 for item in kecamatan_list if item['type'] == 'academic')
        regular_count = sum(1 for item in kecamatan_list if item['type'] == 'regular')
        
        # Database stats
        conn = get_db_connection()
        with conn.cursor() as cur:
            cur.execute('SELECT COUNT(DISTINCT kecamatan) as total_kecamatan FROM tb_dataset')
            db_result = cur.fetchone()
            total_kecamatan_db = db_result['total_kecamatan'] if db_result else 0
            
            cur.execute('SELECT COUNT(*) as total_records FROM tb_dataset')
            db_result = cur.fetchone()
            total_records = db_result['total_records'] if db_result else 0
        conn.close()
        
        summary = {
            'total_unique_models': len(unique_models),
            'total_unique_sessions': len(kecamatan_list),
            'simplified_sessions': simplified_count,
            'academic_sessions': academic_count,
            'regular_sessions': regular_count,
            'total_kecamatan_db': total_kecamatan_db,
            'total_records_db': total_records,
            'model_coverage_percentage': round((len(unique_models) / max(total_kecamatan_db, 1)) * 100, 2),
            'last_updated': datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        }
        
        return jsonify({
            'success': True,
            'data': summary
        })
    
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500

#-------Debug Route---------#
@app.route('/debug/kecamatan_files')
@login_required
def debug_kecamatan_files():
    """Debug route untuk troubleshooting"""
    results_path = 'results/'
    
    simplified_files = glob.glob(f"{results_path}*_simplified_session.json")
    academic_files = glob.glob(f"{results_path}*_academic_training_session.json")
    regular_files = glob.glob(f"{results_path}*_training_session.json")
    
    debug_info = {
        'results_path': results_path,
        'simplified_files': [Path(f).name for f in simplified_files],
        'academic_files': [Path(f).name for f in academic_files],
        'regular_files': [Path(f).name for f in regular_files],
        'unique_kecamatan': get_unique_kecamatan_sessions(),
        'total_simplified': len(simplified_files),
        'total_academic': len(academic_files),
        'total_regular': len(regular_files),
        'total_unique': len(get_unique_kecamatan_sessions())
    }
    
    return jsonify(debug_info)

if __name__ == '__main__':
    # Test database connection on startup
    print("Testing database connection...")
    if test_db_connection():
        print("Starting Flask application...")
        app.run(debug=True)
    else:
        print("Failed to start: Database connection error")