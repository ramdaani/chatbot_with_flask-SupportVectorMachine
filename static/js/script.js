document.addEventListener('DOMContentLoaded', function() {
    const chatBox = document.getElementById('chat-box');
    const userInput = document.getElementById('user-input');
    const sendButton = document.getElementById('send-button');

    // Fungsi untuk menambahkan pesan ke kotak chat
    function addMessage(message, sender) {
        const messageDiv = document.createElement('div');
        messageDiv.classList.add('message', `${sender}-message`);
        messageDiv.textContent = message;
        chatBox.appendChild(messageDiv);
        // Otomatis scroll ke bawah
        chatBox.scrollTop = chatBox.scrollHeight;
    }

    // Fungsi untuk mengirim pesan ke backend Flask
    async function sendMessage() {
        const message = userInput.value.trim();
        if (message === '') return; // Jangan kirim pesan kosong

        addMessage(message, 'user'); // Tampilkan pesan pengguna
        userInput.value = ''; // Kosongkan input

        try {
            const response = await fetch('/chat', {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json'
                },
                body: JSON.stringify({ message: message })
            });

            const data = await response.json();
            addMessage(data.response, 'bot'); // Tampilkan pesan dari bot
        } catch (error) {
            console.error('Error:', error);
            addMessage('Maaf, terjadi kesalahan. Silakan coba lagi nanti.', 'bot');
        }
    }

    // Event Listener untuk tombol Kirim
    sendButton.addEventListener('click', sendMessage);

    // Event Listener untuk tombol Enter di input/textarea
    userInput.addEventListener('keypress', function(e) {
        if (e.key === 'Enter' && !e.shiftkey) {
            e.preventDefault();
            sendMessage();
        }
    });
});