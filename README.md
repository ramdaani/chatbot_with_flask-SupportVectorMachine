# Simple Chatbot with Text Classification (SVM) using Flask

[![Python](https://img.shields.io/badge/Python-3.x-blue.svg?logo=python)](https://www.python.org/)
[![Flask](https://img.shields.io/badge/Flask-2.x-lightgrey.svg?logo=flask)](https://flask.palletsprojects.com/)
[![Scikit-learn](https://img.shields.io/badge/Scikit--learn-orange.svg?logo=scikit-learn)](https://scikit-learn.org/stable/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](https://opensource.org/licenses/MIT)

## Deskripsi Proyek

Proyek ini menghadirkan sebuah chatbot sederhana yang dibangun menggunakan framework web **Flask** di Python. Inti dari chatbot ini adalah kemampuannya untuk memahami maksud dari pertanyaan pengguna melalui **klasifikasi teks** menggunakan algoritma **Support Vector Machine (SVM)** dari library `scikit-learn`. Setelah pertanyaan diklasifikasikan ke dalam kategori yang telah ditentukan (misalnya, `rekening_dibekukan`, `e_commerce_pajak`, `tanah_diambil_negara`), chatbot akan memberikan respons otomatis yang relevan.

Ini adalah proyek end-to-end yang mencakup:
* Pengumpulan dan preprocessing data teks.
* Ekstraksi fitur teks menggunakan TF-IDF Vectorizer.
* Pelatihan model klasifikasi SVM.
* Implementasi antarmuka web sederhana dengan HTML, CSS, dan JavaScript untuk interaksi pengguna.
* Deployment model ke aplikasi Flask.

## Fitur Utama

* **Klasifikasi Teks:** Menggunakan SVM untuk mengkategorikan pertanyaan pengguna.
* **Respons Otomatis:** Memberikan jawaban yang telah ditentukan berdasarkan kategori pertanyaan.
* **Antarmuka Web Interaktif:** Pengguna dapat mengetik pertanyaan dan melihat respons langsung di browser.
* **Modular:** Struktur kode yang terorganisir untuk kemudahan pengembangan dan pemeliharaan.
* **Pengolahan Teks:** Preprocessing dasar seperti *lowercase* dan penghapusan karakter non-alfanumerik.

## Struktur Proyek

.
├── app.py                      # Aplikasi Flask utama, logika chatbot, pelatihan/pemuatan model
├── chatbot_data.csv            # Dataset untuk pelatihan model (pertanyaan;label)
├── models/
│   ├── svm_chatbot_model.pkl   # Model SVM yang telah dilatih
│   └── tfidf_vectorizer.pkl    # TF-IDF Vectorizer yang telah dilatih
├── static/
│   ├── css/
│   │   └── style.css           # File CSS untuk styling antarmuka web
│   └── js/
│       └── script.js           # File JavaScript untuk interaksi frontend
└── templates/
└── index.html              # File HTML untuk antarmuka pengguna


## Persyaratan (Requirements)

Pastikan Anda telah menginstal Python 3.x. Kemudian instal library Python yang diperlukan:

```bash
pip install Flask scikit-learn pandas
Cara Menjalankan Proyek
1. Persiapan Data
Pastikan Anda memiliki file chatbot_data.csv di folder data/ dengan format yang benar:

Code snippet

"text";"label"
"rekening saya tiba-tiba tidak bisa digunakan, kenapa ya?";"rekening_dibekukan"
"apakah semua transaksi di e-commerce akan dikenakan pajak?";"e_commerce_pajak"
"apakah tanah yang ditelantarkan bisa diambil alih negara?";"tanah_diambil_negara"
# ... dan seterusnya ...
Penting: Pastikan setiap baris data berada di baris baru, kolom dipisahkan oleh titik koma (;), dan teks serta label diapit oleh tanda kutip ganda (").

2. Pelatihan dan Penyimpanan Model
Anda perlu menjalankan script app.py untuk melatih model dan menyimpannya. Bagian pelatihan model biasanya ada di dalam app.py atau Anda bisa membuat script terpisah untuk training. Pastikan model (svm_chatbot_model.pkl) dan vectorizer (tfidf_vectorizer.pkl) tersimpan di folder models/.

Contoh bagian kode pelatihan di app.py:

Python

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import SVC
import pickle
import re

# ... (bagian lain dari Flask app) ...

# Fungsi preprocessing teks
def preprocess_text(text):
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = re.sub(r'[^a-z0-9\s]', '', text)
    return text

# Bagian pelatihan model (pastikan dijalankan satu kali untuk menyimpan model)
def train_and_save_model():
    df = pd.read_csv('data/chatbot_data.csv', sep=';')
    df['text'] = df['text'].astype(str) # Pastikan kolom text adalah string
    df['text_processed'] = df['text'].apply(preprocess_text)

    X = df['text_processed']
    y = df['label']

    vectorizer = TfidfVectorizer()
    X_vectorized = vectorizer.fit_transform(X)

    model = SVC(kernel='linear', probability=True) # probability=True opsional jika ingin akses probabilitas
    model.fit(X_vectorized, y)

    # Simpan model dan vectorizer
    with open('models/svm_chatbot_model.pkl', 'wb') as f:
        pickle.dump(model, f)
    with open('models/tfidf_vectorizer.pkl', 'wb') as f:
        pickle.dump(vectorizer, f)
    print("Model dan Vectorizer berhasil dilatih dan disimpan.")

# Jalankan ini pertama kali untuk melatih dan menyimpan model
if __name__ == '__main__':
    train_and_save_model() # Pastikan Anda memanggil fungsi ini
    # ... (lanjutkan dengan app.run() atau run_with_ngrok(app) jika ingin menjalankan Flask)
3. Menjalankan Aplikasi Flask
Setelah model dan vectorizer disimpan, Anda dapat menjalankan aplikasi Flask:

Bash

python app.py
Aplikasi akan berjalan di http://127.0.0.1:5000/ secara default. Buka URL ini di browser Anda.

Menjalankan di Google Colab (Opsional)
Jika Anda ingin menjalankan proyek di Google Colab, Anda perlu menginstal flask-ngrok untuk membuat URL publik:

Instal library:

Bash

!pip install flask scikit-learn pandas flask-ngrok
Buat struktur folder:

Python

!mkdir templates
!mkdir static
!mkdir static/css
!mkdir static/js
!mkdir models
!mkdir data
Upload file: Unggah semua file (app.py, index.html, style.css, script.js, chatbot_data.csv) ke lokasi yang sesuai di Colab. Pastikan juga file .pkl berada di models/ setelah Anda melatihnya.

Modifikasi app.py untuk Ngrok:
Tambahkan di bagian atas app.py:

Python

from flask_ngrok import run_with_ngrok
Dan ubah di bagian if __name__ == '__main__'::

Python

if __name__ == '__main__':
    train_and_save_model() # Panggil jika belum pernah dilatih
    run_with_ngrok(app)
    app.run()
Jalankan app.py: Jalankan cell yang berisi kode app.py di Colab. Anda akan mendapatkan URL publik dari ngrok yang bisa diakses dari mana saja.

Kontribusi
Kontribusi dipersilakan! Jika Anda menemukan bug atau memiliki ide untuk fitur baru, silakan buka issue atau buat pull request.

Lisensi
Proyek ini dilisensikan di bawah Lisensi MIT. Lihat file LICENSE untuk detail lebih lanjut.