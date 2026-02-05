import streamlit as st
import joblib
import string
import nltk
import pandas as pd
from nltk.corpus import stopwords

# Download NLTK data
nltk.download('stopwords', quiet=True)

# Page configuration
st.set_page_config(
    page_title="SMS Spam Detection",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Initialize session state
if 'page' not in st.session_state:
    st.session_state.page = 'intro'

# Sidebar navigation
st.sidebar.markdown("<h2 style='color: #64ffda; font-weight: bold; text-align: center; margin-bottom: 30px;'>📊 Navigation</h2>", unsafe_allow_html=True)
page = st.sidebar.radio(
    "Select Page:",
    ["🏢 Project Overview", "🎯 Live Demo", "⚡ Real-time Classifier"]
)

# Update session state based on selection
if page == "🏢 Project Overview":
    st.session_state.page = 'intro'
elif page == "🎯 Live Demo":
    st.session_state.page = 'demo'
else:
    st.session_state.page = 'classify'

# Professional redesigned theme CSS
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');

.stApp {
    background: radial-gradient(circle at 20% 80%, #120458 0%, #000000 50%, #1a0033 100%);
    font-family: 'Inter', sans-serif;
}

.main-header {
    text-align: center;
    color: #ffffff;
    font-size: 3.5rem;
    font-weight: 800;
    margin-bottom: 1rem;
    text-shadow: 0 0 30px rgba(100,255,218,0.5);
    background: linear-gradient(45deg, #64ffda, #00bcd4, #ff6b6b);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
}

.sub-header {
    text-align: center;
    color: #b8c5d6;
    font-size: 1.4rem;
    margin-bottom: 3rem;
    font-weight: 500;
    text-shadow: 0 2px 4px rgba(0,0,0,0.3);
}

.info-card {
    background: linear-gradient(145deg, rgba(255,255,255,0.08), rgba(255,255,255,0.02));
    border-radius: 20px;
    padding: 30px;
    margin: 25px 0;
    border: 1px solid rgba(100,255,218,0.15);
    backdrop-filter: blur(20px);
    box-shadow: 0 8px 32px rgba(0,0,0,0.3);
    transition: all 0.3s ease;
}

.info-card:hover {
    transform: translateY(-5px);
    box-shadow: 0 15px 40px rgba(100,255,218,0.2);
    border-color: rgba(100,255,218,0.3);
}

.accuracy-table {
    background: linear-gradient(145deg, rgba(100,255,218,0.1), rgba(0,188,212,0.05));
    border-radius: 15px;
    padding: 25px;
    margin: 25px 0;
    border: 2px solid rgba(100,255,218,0.2);
    box-shadow: 0 10px 30px rgba(0,0,0,0.2);
}

.stTextArea > div > div > textarea {
    background: linear-gradient(145deg, rgba(255,255,255,0.1), rgba(255,255,255,0.05));
    color: #ffffff;
    border: 2px solid #64ffda;
    border-radius: 15px;
    font-size: 18px;
    font-weight: 500;
    padding: 15px;
    font-family: 'Inter', sans-serif;
}

.stButton > button {
    background: linear-gradient(135deg, #64ffda 0%, #00bcd4 50%, #0097a7 100%);
    color: #000000;
    border: none;
    border-radius: 30px;
    font-weight: 700;
    font-size: 20px;
    padding: 1rem 3rem;
    transition: all 0.4s ease;
    box-shadow: 0 8px 25px rgba(100,255,218,0.3);
    font-family: 'Inter', sans-serif;
}

.stButton > button:hover {
    background: linear-gradient(135deg, #4fd3b8 0%, #00acc1 50%, #00838f 100%);
    transform: translateY(-3px);
    box-shadow: 0 12px 35px rgba(100,255,218,0.5);
}

.metric-card {
    background: linear-gradient(135deg, rgba(100,255,218,0.15), rgba(0,188,212,0.1));
    border-radius: 15px;
    padding: 25px;
    text-align: center;
    border: 2px solid rgba(100,255,218,0.3);
    box-shadow: 0 8px 25px rgba(0,0,0,0.2);
    transition: all 0.3s ease;
}

.metric-card:hover {
    transform: scale(1.05);
    box-shadow: 0 12px 35px rgba(100,255,218,0.3);
}

.result-spam {
    background: linear-gradient(135deg, #ff4757, #ff3742);
    color: white;
    padding: 30px;
    border-radius: 20px;
    text-align: center;
    font-size: 2rem;
    font-weight: 800;
    margin: 30px 0;
    box-shadow: 0 10px 30px rgba(255,71,87,0.4);
    animation: pulse 2s infinite;
}

.result-ham {
    background: linear-gradient(135deg, #2ed573, #1dd1a1);
    color: white;
    padding: 30px;
    border-radius: 20px;
    text-align: center;
    font-size: 2rem;
    font-weight: 800;
    margin: 30px 0;
    box-shadow: 0 10px 30px rgba(46,213,115,0.4);
    animation: pulse 2s infinite;
}

@keyframes pulse {
    0% { transform: scale(1); }
    50% { transform: scale(1.02); }
    100% { transform: scale(1); }
}

.sidebar .sidebar-content {
    background: linear-gradient(180deg, rgba(18,4,88,0.9), rgba(26,0,51,0.9));
}

h1, h2, h3, h4, h5, h6 {
    font-family: 'Inter', sans-serif;
    font-weight: 700;
}

p, li, span {
    font-family: 'Inter', sans-serif;
    font-weight: 500;
}

.stDataFrame {
    background: rgba(255,255,255,0.05);
    border-radius: 10px;
    overflow: hidden;
}

.stRadio > div {
    background: rgba(255,255,255,0.05);
    border-radius: 10px;
    padding: 10px;
}
</style>
""", unsafe_allow_html=True)

# Load models
@st.cache_resource
def load_models():
    try:
        nb_model = joblib.load('naive_bayes_model.pkl')
        vectorizer = joblib.load('tfidf_vectorizer.pkl')
        return nb_model, vectorizer
    except FileNotFoundError:
        st.error("Model files not found. Please run model_training.py first.")
        return None, None

# Text preprocessing function
def preprocess_text(text):
    text = text.lower()
    text = text.translate(str.maketrans('', '', string.punctuation))
    stop_words = set(stopwords.words('english'))
    words = text.split()
    words = [word for word in words if word not in stop_words]
    return ' '.join(words)

# Page routing
if st.session_state.page == 'intro':
    # Introduction Page
    st.markdown('<h1 class="main-header">🛡️ SMS Spam Detection System</h1>', unsafe_allow_html=True)
    st.markdown('<p class="sub-header">Advanced NLP-powered spam classification using machine learning</p>', unsafe_allow_html=True)
    
    # Project Description
    st.markdown("""
    <div class="info-card">
    <h2 style="color: #64ffda; margin-bottom: 25px; font-weight: 800; font-size: 2rem;">📊 Project Description</h2>
    <p style="color: #ffffff; line-height: 2; font-size: 1.2rem; font-weight: 600;">
    This project focuses on building a machine learning model to automatically classify text messages as spam or ham (not spam). 
    The system uses Natural Language Processing (NLP) techniques to preprocess text data and extract meaningful features. 
    Various classification algorithms are trained and evaluated to achieve high accuracy in detecting unwanted messages.
    </p>
    </div>
    """, unsafe_allow_html=True)
    
    # Key Features
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("""
        <div class="info-card">
        <h3 style="color: #64ffda; margin-bottom: 20px; font-weight: 800; font-size: 1.5rem;">⚙️ Core Features</h3>
        <ul style="color: #ffffff; line-height: 2.2; font-weight: 700; font-size: 1.1rem;">
        <li><strong style="color: #64ffda;">🔍 Text Preprocessing:</strong> Tokenization, stopword removal, stemming/lemmatization</li>
        <li><strong style="color: #64ffda;">📊 Feature Extraction:</strong> TF-IDF vectorization and Bag of Words</li>
        <li><strong style="color: #64ffda;">🤖 ML Models:</strong> Naive Bayes, Logistic Regression, SVM algorithms</li>
        <li><strong style="color: #64ffda;">📈 Performance Metrics:</strong> Accuracy, precision, recall, F1-score evaluation</li>
        <li><strong style="color: #64ffda;">⚡ Real-time Prediction:</strong> Instant classification for new messages</li>
        </ul>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown("""
        <div class="info-card">
        <h3 style="color: #64ffda; margin-bottom: 20px; font-weight: 800; font-size: 1.5rem;">🛠️ Technology Stack</h3>
        <ul style="color: #ffffff; line-height: 2.2; font-weight: 700; font-size: 1.1rem;">
        <li><strong style="color: #64ffda;">🐍 Python:</strong> Core programming language</li>
        <li><strong style="color: #64ffda;">📁 Pandas & NumPy:</strong> Data manipulation and analysis</li>
        <li><strong style="color: #64ffda;">🤖 Scikit-learn:</strong> Machine learning framework</li>
        <li><strong style="color: #64ffda;">📝 NLTK:</strong> Natural language processing toolkit</li>
        <li><strong style="color: #64ffda;">📈 Matplotlib & Seaborn:</strong> Data visualization libraries</li>
        </ul>
        </div>
        """, unsafe_allow_html=True)
    
    # Outcome
    st.markdown("""
    <div class="info-card">
    <h3 style="color: #64ffda; margin-bottom: 15px;">🎯 Outcome</h3>
    <p style="color: #ffffff; line-height: 1.8; font-size: 1.1rem;">
    The model successfully classifies messages with high accuracy and helps reduce unwanted spam, 
    demonstrating practical use of NLP and supervised machine learning in real-world applications.
    </p>
    </div>
    """, unsafe_allow_html=True)
    
    # Model Performance
    st.markdown("""
    <div class="accuracy-table">
    <h3 style="color: #64ffda; text-align: center; margin-bottom: 20px;">📊 Model Performance Comparison</h3>
    </div>
    """, unsafe_allow_html=True)
    
    accuracy_data = {
        'Text Preprocessing': [
            'TF-IDF + PorterStemmer',
            'CountVectorizer + PorterStemmer', 
            'CountVectorizer + WordnetLemmatizer',
            'TF-IDF + WordnetLemmatizer'
        ],
        'Logistic Regression': ['96.68%', '98.65%', '98.56%', '96.41%'],
        'Multinomial NB': ['97.30%', '98.56%', '98.29%', '97.48%'],
        'Support Vector Machine': ['98.47%', '98.74%', '98.38%', '98.47%'],
        'Decision Tree': ['96.68%', '97.84%', '97.75%', '96.86%']
    }
    
    df_accuracy = pd.DataFrame(accuracy_data)
    st.dataframe(df_accuracy, use_container_width=True)
    
    # Current Model Info
    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown("""
        <div class="metric-card">
        <h4 style="color: #64ffda;">Current Model</h4>
        <p style="color: #ffffff; font-size: 1.2rem;">Multinomial Naive Bayes</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown("""
        <div class="metric-card">
        <h4 style="color: #64ffda;">Preprocessing</h4>
        <p style="color: #ffffff; font-size: 1.2rem;">TF-IDF Vectorizer</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col3:
        st.markdown("""
        <div class="metric-card">
        <h4 style="color: #64ffda;">Accuracy</h4>
        <p style="color: #ffffff; font-size: 1.2rem;">97.30%</p>
        </div>
        """, unsafe_allow_html=True)

elif st.session_state.page == 'demo':
    # Demo Page
    st.markdown('<h1 class="main-header">🎯 Interactive Demo</h1>', unsafe_allow_html=True)
    st.markdown('<p class="sub-header">Explore real-world classification examples</p>', unsafe_allow_html=True)
    
    # Demo examples
    demo_examples = [
        {
            "message": "Congratulations! You've won a $1000 gift card. Click here to claim now!",
            "type": "SPAM",
            "reason": "Contains typical spam indicators: congratulations, money prize, urgent action"
        },
        {
            "message": "Hey, are we still meeting for lunch tomorrow at 12?",
            "type": "HAM",
            "reason": "Normal conversational message about meeting plans"
        },
        {
            "message": "URGENT! Your account will be suspended. Call 555-0123 immediately!",
            "type": "SPAM",
            "reason": "Uses urgency tactics and suspicious phone number"
        },
        {
            "message": "Thanks for the birthday wishes! Had a great time at the party.",
            "type": "HAM",
            "reason": "Personal message expressing gratitude"
        }
    ]
    
    st.markdown("""
    <div class="info-card">
    <h3 style="color: #64ffda; margin-bottom: 15px;">📝 Example Classifications</h3>
    <p style="color: #ffffff;">Here are some examples of how the model classifies different types of messages:</p>
    </div>
    """, unsafe_allow_html=True)
    
    for i, example in enumerate(demo_examples):
        if example["type"] == "SPAM":
            result_class = "result-spam"
            icon = "🚨"
        else:
            result_class = "result-ham"
            icon = "✅"
        
        st.markdown(f"""
        <div class="info-card">
        <h4 style="color: #64ffda;">Example {i+1}</h4>
        <p style="color: #ffffff; font-style: italic; margin: 10px 0;">"<strong>{example['message']}</strong>"</p>
        <div class="{result_class}" style="margin: 15px 0; padding: 15px;">
        {icon} {example['type']}
        </div>
        <p style="color: #ffffff; font-size: 0.9rem;"><strong>Why:</strong> {example['reason']}</p>
        </div>
        """, unsafe_allow_html=True)

else:
    # Live Classification Page
    st.markdown('<h1 class="main-header">⚡ Real-time Classifier</h1>', unsafe_allow_html=True)
    st.markdown('<p class="sub-header">Advanced spam detection powered by machine learning</p>', unsafe_allow_html=True)
    
    # Load models and create classification interface
    nb_model, vectorizer = load_models()
    
    if nb_model is not None and vectorizer is not None:
        # Input Section
        st.markdown("""
        <div class="info-card">
        <h3 style="color: #64ffda; margin-bottom: 15px;">📝 Test the Model</h3>
        <p style="color: #ffffff;">Enter a message below to classify it as spam or legitimate (ham)</p>
        </div>
        """, unsafe_allow_html=True)
        
        # Text input
        message = st.text_area("Enter your message:", height=120, placeholder="Type your SMS message here...")
        
        # Predict button
        col1, col2, col3 = st.columns([1,2,1])
        with col2:
            predict_btn = st.button("🔍 Analyze Message", use_container_width=True)
        
        if predict_btn:
            if message:
                # Preprocess message
                processed_message = preprocess_text(message)
                
                # Vectorize
                message_tfidf = vectorizer.transform([processed_message])
                
                # Predict
                prediction = nb_model.predict(message_tfidf)[0]
                probability = nb_model.predict_proba(message_tfidf)[0]
                
                # Display result with professional styling
                if prediction == 1:
                    st.markdown(f"""
                    <div class="result-spam">
                    🚨 SPAM DETECTED
                    <br><small>Confidence: {probability[1]:.1%}</small>
                    </div>
                    """, unsafe_allow_html=True)
                else:
                    st.markdown(f"""
                    <div class="result-ham">
                    ✅ LEGITIMATE MESSAGE
                    <br><small>Confidence: {probability[0]:.1%}</small>
                    </div>
                    """, unsafe_allow_html=True)
                
                # Additional info
                st.markdown("""
                <div class="info-card">
                <h4 style="color: #64ffda;">📊 Analysis Details</h4>
                <p style="color: #ffffff;">This prediction is based on TF-IDF vectorization and Multinomial Naive Bayes classification with 97.30% accuracy on test data.</p>
                </div>
                """, unsafe_allow_html=True)
            else:
                st.warning("⚠️ Please enter a message to classify")
    else:
        st.markdown("""
        <div class="info-card">
        <h3 style="color: #ff6b6b;">⚠️ Model Not Found</h3>
        <p style="color: #ffffff;">Please run <code>python model_training.py</code> first to train the models.</p>
        </div>
        """, unsafe_allow_html=True)