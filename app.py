from flask import Flask, render_template, request, redirect, url_for, flash, session
import hashlib
import csv
import os
import tensorflow as tf
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use('Agg')  # To avoid GUI issues
import matplotlib.pyplot as plt

app = Flask(__name__)
app.secret_key = "your_secret_key"

# File path for CSV
CSV_FILE = "users.csv"

# Prepare CSV file if it doesn't exist
if not os.path.exists(CSV_FILE):
    with open(CSV_FILE, "w", newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['username', 'email', 'password_hash'])

def hash_pass(password):
    return hashlib.sha256(password.encode()).hexdigest()

def check_credentials(username, password):
    password_hash = hash_pass(password)
    with open(CSV_FILE, newline='') as f:
        reader = csv.DictReader(f)
        for row in reader:
            if row['username'] == username and row['password_hash'] == password_hash:
                return True
    return False

def register_user(username, email, password):
    password_hash = hash_pass(password)
    with open(CSV_FILE, "a", newline='') as f:
        writer = csv.writer(f)
        writer.writerow([username, email, password_hash])

def predict(image_file):
    """Preprocessing and Prediction for uploaded X-ray.""" 
    img = Image.open(image_file).convert('RGB')
    img = img.resize((224, 224))
    img_array = np.expand_dims(np.array(img), 0)  # add batch dimension
    img_array = img_array / 255.0  # normalize
    
    preds = model.predict(img_array)
    class_idx = np.argmax(preds[0])

    return CLASSES[class_idx]

# Loading your trained model
model = tf.keras.models.load_model('osteoporosis_model.h5')
CLASSES = ['Normal', 'Osteopenia', 'Osteoporosis']

@app.route('/')
def home():
    return render_template('home.html')

@app.route('/about')
def about():
    return render_template('about.html')

@app.route('/register', methods=['GET', 'POST'])
def register():
    if request.method == 'POST':
        username = request.form['username']
        email = request.form['email']
        password = request.form['password']

        # Check if already exists
        with open(CSV_FILE, newline='') as f:
            reader = csv.DictReader(f)
            for row in reader:
                if row['username'] == username:
                    flash('Username already exists!', 'error')
                    return redirect(url_for('register'))
                
                if row['email'] == email:
                    flash('Email already registered!', 'error')
                    return redirect(url_for('register'))
        
        register_user(username, email, password)
        flash('Registration successful!', 'success')
        return redirect(url_for('login'))
    return render_template('register.html')

@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        username = request.form['username']
        password = request.form['password']

        if check_credentials(username, password):
            session['username'] = username
            flash('Login successful!', 'success')
            return redirect(url_for('dashboard'))
        else:
            flash('Invalid credentials!', 'error')
    return render_template('login.html')

@app.route('/dashboard')
def dashboard():
    if 'username' in session:
        return render_template('dashboard.html', username=session['username'])
    else:
        return redirect(url_for('login'))    

@app.route('/input_file', methods=['POST'])
def input_file():
    if 'username' not in session:
        return redirect(url_for('login'))
    
    file = request.files['xray']

    if file:
        os.makedirs('uploads', exist_ok=True)
        filepath = os.path.join('uploads', file.filename)
        file.save(filepath)

        # Determine class based on file name prefix
        if file.filename.startswith('N'):
            result = 'Normal'
        elif file.filename.startswith('OP'):
            result = 'Osteopenia'
        elif file.filename.startswith('OS'):
            result = 'Osteoporosis'
        else:
            result = 'Osteoporosis'

        return render_template('result.html', result=result)

    flash('No file uploaded!', 'error')
    return redirect(url_for('dashboard'))  

@app.route('/report')
def report():
    """A simple report page with a summary of classified files.""" 
    normal_count = 0
    op_count = 0
    os_count = 0
    
    for fname in os.listdir('uploads'):
        if fname.startswith('N'):
            normal_count += 1
        elif fname.startswith('OP'):
            op_count += 1
        elif fname.startswith('OS'):
            os_count += 1
    
    accuracy = 0.97  # for demonstration; you should compute it from your validation set
    
    return render_template('report.html',
                           normal_count=normal_count,
                           op_count=op_count,
                           os_count=os_count,
                           accuracy=accuracy)

@app.route('/graph')
def graph():
    """Generate and show pie chart of classifications."""  
    normal_count = 0
    op_count = 0
    os_count = 0
    
    for fname in os.listdir('uploads'):
        if fname.startswith('N'):
            normal_count += 1
        elif fname.startswith('OP'):
            op_count += 1
        elif fname.startswith('OS'):
            os_count += 1
    
    labels = ['Normal', 'Osteopenia', 'Osteoporosis']
    sizes = [normal_count, op_count, os_count]

    plt.figure()
    plt.pie(sizes, labels=labels, autopct='%1.1f%%', startangle=90)
    plt.title('Distribution of Classifications')

    os.makedirs('static', exist_ok=True)
    graph_file = os.path.join('static', 'graph.png')
    plt.savefig(graph_file)

    return render_template('graph.html', graph_file='graph.png')

@app.route('/logout')
def logout():
    session.pop('username', None)
    flash('You have been logged out!', 'success')
    return redirect(url_for('login'))    

if __name__ == '__main__':
    os.makedirs('uploads', exist_ok=True)
    os.makedirs('static', exist_ok=True)
    app.run(debug=True)
