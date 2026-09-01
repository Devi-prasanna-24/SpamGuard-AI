import gradio as gr
import joblib


# ==========================================
# LOAD TRAINED MODEL AND TF-IDF VECTORIZER
# ==========================================

model = joblib.load("spam_model.pkl")
vectorizer = joblib.load("tfidf_vectorizer.pkl")


# ==========================================
# SPAM DETECTION FUNCTION
# ==========================================

def predict_spam(message):

    if message is None or message.strip() == "":
        return "⚠️ Please enter a message."

    # Convert text using the SAME TF-IDF vectorizer
    message_vector = vectorizer.transform([message])

    # Predict using trained model
    prediction = model.predict(message_vector)[0]

    # Some models return 0 = ham and 1 = spam
    if prediction == 1:
        return "🚨 SPAM MESSAGE DETECTED"

    else:
        return "✅ SAFE MESSAGE — HAM"


# ==========================================
# CSS
# DARK BLUE + VIOLET + LIGHT BLUE
# ==========================================

css = """

body {
    background: linear-gradient(
        135deg,
        #020617,
        #071642,
        #160b3d
    );
}

.gradio-container {
    max-width: 950px !important;
    margin: auto !important;

    background: linear-gradient(
        135deg,
        #071642,
        #100b35
    );

    border: 2px solid #7045ff;
    border-radius: 28px;

    padding: 30px !important;

    box-shadow:
        0 0 35px rgba(112,69,255,0.4);
}

.title {
    text-align: center;

    font-size: 46px;

    font-weight: bold;

    color: #8b6cff;

    text-shadow:
        0 0 20px rgba(139,108,255,0.8);
}

.subtitle {
    text-align: center;

    font-size: 21px;

    color: #5ed7ff;

    margin-top: 10px;
}

.description {
    text-align: center;

    color: #91cfee;

    font-size: 16px;
}

.card {
    background: #081744;

    border: 1px solid #426ee8;

    border-radius: 20px;

    padding: 20px;

    box-shadow:
        0 0 20px rgba(70,120,230,0.2);
}

label {
    color: #69cfff !important;

    font-weight: bold !important;
}

textarea {
    background: #050f31 !important;

    color: #d2f3ff !important;

    border: 2px solid #5361d8 !important;

    border-radius: 16px !important;

    font-size: 16px !important;
}

textarea::placeholder {
    color: #6d91b5 !important;
}

#check-button {
    background: linear-gradient(
        90deg,
        #3820a8,
        #7045ff,
        #36bce8
    ) !important;

    color: white !important;

    border: 1px solid #73d9ff !important;

    border-radius: 16px !important;

    font-size: 18px !important;

    font-weight: bold !important;

    height: 55px !important;

    box-shadow:
        0 0 20px rgba(80,150,255,0.5);
}

#check-button:hover {
    box-shadow:
        0 0 30px rgba(100,200,255,0.8);
}

.result-box textarea {
    background: #050f31 !important;

    color: #72d8ff !important;

    border: 2px solid #784cff !important;

    border-radius: 16px !important;

    font-size: 20px !important;

    font-weight: bold !important;

    text-align: center !important;
}

h3 {
    color: #947aff !important;
}

p {
    color: #8dcbea;
}

footer {
    display: none !important;
}

"""


# ==========================================
# CREATE GRADIO APP
# ==========================================

with gr.Blocks(
    css=css,
    title="SpamGuard AI"
) as demo:

    # HEADER
    gr.HTML(
        """
        <div>

            <div class="title">
                🛡️ SpamGuard AI
            </div>

            <div class="subtitle">
                Intelligent Spam Detection System
            </div>

            <p class="description">
                🔤 NLP + 🧠 Machine Learning
                for Smart Message Protection
            </p>

        </div>
        """
    )


    # MESSAGE INPUT
    with gr.Group(elem_classes="card"):

        message = gr.Textbox(
            label="💬 ENTER YOUR MESSAGE",

            placeholder=(
                "Type your SMS or email message here..."
            ),

            lines=6
        )

        check_button = gr.Button(
            "🔍 CHECK MESSAGE",

            elem_id="check-button"
        )


    # RESULT
    with gr.Group(elem_classes="card"):

        result = gr.Textbox(
            label="📊 DETECTION RESULT",

            lines=2,

            elem_classes="result-box"
        )


    # EXAMPLES
    gr.Markdown(
        """
        ### ✨ TRY SAMPLE MESSAGES
        """
    )

    gr.Examples(
        examples=[
            [
                "Congratulations! You have won a free iPhone. Click here to claim your prize!"
            ],
            [
                "URGENT! You have won Rs. 50,000. Claim your cash prize now!"
            ],
            [
                "Hey, are you coming to college today?"
            ],
            [
                "Can you send me today's assignment?"
            ],
            [
                "Please call me when you reach home."
            ]
        ],

        inputs=message
    )


    # HOW IT WORKS
    gr.Markdown(
        """
        ---

        ### 🤖 HOW IT WORKS

        **💬 Message**
        →
        **🔤 TF-IDF**
        →
        **🧠 ML Model**
        →
        **📊 Result**

        🔵 Dark Blue &nbsp;&nbsp;
        🟣 Violet &nbsp;&nbsp;
        💠 Light Blue
        """
    )


    # BUTTON CONNECTION
    check_button.click(
        fn=predict_spam,

        inputs=message,

        outputs=result
    )


# ==========================================
# START APPLICATION
# ==========================================

demo.launch(
    server_name="0.0.0.0",
    server_port=7860
)

