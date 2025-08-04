from flask import Flask, request, jsonify, render_template
import joblib
import os
import re

app = Flask(__name__)

# --- Lokasi Model dan Vectorizer ---
# Pastikan jalur ini benar relatif terhadap app.py
MODEL_PATH = os.path.join('models', 'svm_chatbot_model.pkl')
VECTORIZER_PATH = os.path.join('models', 'tfidf_vectorizer.pkl')

# --- Memuat Model dan Vectorizer ---
try:
    model_svm = joblib.load(MODEL_PATH)
    vectorizer = joblib.load(VECTORIZER_PATH)
    print("Model SVM dan TF-IDF Vectorizer berhasil dimuat.")
except FileNotFoundError:
    print(f"Error: Pastikan file model dan vectorizer ada di folder '{os.path.join(os.getcwd(), 'models')}/'.")
    print(f"Mencoba memuat dari: {MODEL_PATH} dan {VECTORIZER_PATH}")
    # Anda bisa exit() atau memberikan fallback logic jika file tidak ditemukan
    # Untuk development awal, bisa jalankan tanpa model jika mau, tapi nanti tidak bisa diprediksi
    model_svm = None
    vectorizer = None
except Exception as e:
    print(f"Error saat memuat model atau vectorizer: {e}")
    model_svm = None
    vectorizer = None

# --- Fungsi Preprocessing Teks (Harus sama dengan saat melatih model!) ---
def preprocess_text(text):
    text = text.lower() # Lowercase
    text = re.sub(r'[^a-z0-9\s]', '', text) # Hapus non-alfanumerik
    # Jika Anda menggunakan stopword removal saat melatih, tambahkan di sini juga:
    # from nltk.corpus import stopwords
    # stop_words = set(stopwords.words('indonesian'))
    # text = ' '.join(word for word in text.split() if word not in stop_words)
    return text

# --- Definisi Jawaban untuk Setiap Label ---
# Ini adalah bagian di mana Anda memetakan label ke jawaban lengkap
responses = {
    "rekening-dibekukan": "Rekening dibekukan dapat disebabkan oleh berbagai faktor seperti transaksi mencurigakan, dokumen tidak lengkap, atau laporan pihak lain. Untuk detail lebih lanjut dan solusi, mohon hubungi layanan nasabah bank terkait atau kunjungi kantor cabang terdekat dengan membawa dokumen identitas.",
    "e-commerce-pajak": "Penjual di e-commerce wajib mematuhi peraturan perpajakan yang berlaku. Besaran pajak dan cara pelaporannya bervariasi tergantung jenis usaha dan omzet. Informasi detail bisa Anda dapatkan dari situs resmi Direktorat Jenderal Pajak atau konsultan pajak.",
    "tanah-diambil-negara": "Tanah yang ditelantarkan atau tidak dimanfaatkan sesuai peruntukan dapat diambil alih oleh negara untuk kepentingan umum, sesuai dengan undang-undang pertanahan. Proses ini melibatkan prosedur hukum dan biasanya ada mekanisme ganti rugi. Untuk kasus spesifik, konsultasikan dengan BPN atau ahli hukum agraria.",
    "default": "Maaf, saya tidak memahami pertanyaan Anda. Bisakah Anda mengulanginya dengan kata kunci yang berbeda atau pertanyaan yang lebih spesifik mengenai rekening dibekukan, pajak e-commerce, atau tanah yang diambil negara?"
}

# --- Rute Utama untuk Halaman Web ---
@app.route('/')
def index():
    return render_template('index.html')

# --- Rute API untuk Chatbot ---
@app.route('/chat', methods=['POST'])
def chat():
    user_message = request.json.get('message')
    if not user_message:
        return jsonify({"response": responses["default"]})

    if model_svm is None or vectorizer is None:
        return jsonify({"response": "Sistem chatbot sedang tidak tersedia. Model atau vectorizer gagal dimuat."})

    # Preprocess pesan pengguna
    processed_message = preprocess_text(user_message)

    # Vektorisasi pesan
    try:
        message_vectorized = vectorizer.transform([processed_message])
    except Exception as e:
        print(f"Error saat vektorisasi pesan: {e}")
        return jsonify({"response": responses["default"]})


    # Prediksi label
    predicted_label = model_svm.predict(message_vectorized)[0]

    # Ambil jawaban berdasarkan label yang diprediksi
    response = responses.get(predicted_label, responses["default"])

    return jsonify({"response": response})

if __name__ == '__main__':
    # Jalankan aplikasi Flask
    # Debug=True hanya untuk pengembangan, jangan gunakan di produksi
    app.run(debug=True)