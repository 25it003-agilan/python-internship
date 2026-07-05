import nltk
from nltk.stem import WordNetLemmatizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np
import random

# Download necessary NLTK data files (runs only once)
nltk.download('punkt', quiet=True)
nltk.download('wordnet', quiet=True)

# Initialize Lemmatizer (converts words to their base form, e.g., "running" -> "run")
lemmatizer = WordNetLemmatizer()

# ==========================================
# 1. KNOWLEDGE BASE (INTENTS)
# ==========================================
# Define the patterns (what users might say) and responses (what the bot will say)
intents = {
    "greeting": {
        "patterns": ["Hi", "Hello", "Hey", "Good morning", "Good evening", "Is anyone there?"],
        "responses": ["Hello! How can I help you today?", "Hi there! What can I do for you?", "Hey! Welcome to our service."]
    },
    "goodbye": {
        "patterns": ["Bye", "See you later", "Goodbye", "I am leaving", "Have a good day", "Exit", "Quit"],
        "responses": ["Sad to see you go! Talk to you later.", "Goodbye! Have a great day!", "See you soon!"]
    },
    "hours": {
        "patterns": ["What are your hours?", "When are you open?", "What time do you close?", "Are you open on weekends?"],
        "responses": ["We are open Monday to Friday, 9 AM to 6 PM.", "Our working hours are 9 AM to 6 PM on weekdays."]
    },
    "services": {
        "patterns": ["What services do you offer?", "What do you do?", "Tell me about your products", "What can you help me with?"],
        "responses": ["We offer web development, mobile app development, and IT consulting.", "We specialize in software development and cloud solutions."]
    },
    "contact": {
        "patterns": ["How can I contact you?", "What is your email?", "Give me your phone number", "Where are you located?"],
        "responses": ["You can reach us at support@company.com or call +1-234-567-890.", "We are located at 123 Tech Park, Bangalore. Email us at support@company.com!"]
    },
    "thanks": {
        "patterns": ["Thanks", "Thank you", "That's helpful", "Awesome, thanks!"],
        "responses": ["You're welcome!", "Happy to help!", "Anytime!"]
    }
}

# ==========================================
# 2. NLP PREPROCESSING
# ==========================================
def preprocess_text(text):
    """Tokenizes and lemmatizes the input text."""
    # Tokenize: split sentence into words
    tokens = nltk.word_tokenize(text.lower())
    # Lemmatize: get the base form of each word
    lemmatized_tokens = [lemmatizer.lemmatize(token) for token in tokens if token.isalnum()]
    return " ".join(lemmatized_tokens)

# ==========================================
# 3. CHATBOT LOGIC
# ==========================================
class NLPChatbot:
    def __init__(self, intents):
        self.intents = intents
        self.corpus = []
        self.intent_labels = []
        self.vectorizer = TfidfVectorizer()
        self.tfidf_matrix = None
        
        self._build_corpus()

    def _build_corpus(self):
        """Prepares the training corpus from the intents."""
        for intent, data in self.intents.items():
            for pattern in data["patterns"]:
                # Preprocess and add to corpus
                self.corpus.append(preprocess_text(pattern))
                self.intent_labels.append(intent)
        
        # Create TF-IDF matrix from the corpus
        self.tfidf_matrix = self.vectorizer.fit_transform(self.corpus)

    def get_response(self, user_input):
        """Finds the best matching intent for the user input."""
        # Preprocess user input
        processed_input = preprocess_text(user_input)
        
        # Transform user input into TF-IDF vector
        user_vector = self.vectorizer.transform([processed_input])
        
        # Calculate cosine similarity between user input and all patterns
        similarities = cosine_similarity(user_vector, self.tfidf_matrix)
        
        # Get the index of the highest similarity score
        best_match_index = np.argmax(similarities)
        best_score = similarities[0, best_match_index]
        
        # Threshold to avoid random matches (if similarity is too low, it's an unknown query)
        if best_score > 0.4:
            matched_intent = self.intent_labels[best_match_index]
            return random.choice(self.intents[matched_intent]["responses"])
        else:
            return "I'm sorry, I didn't quite understand that. Could you please rephrase?"

    def chat(self):
        """Main chat loop."""
        print("🤖 Bot: Hello! I am your IT Assistant. Type 'quit' or 'exit' to stop.")
        print("-" * 50)
        
        while True:
            user_input = input("👤 You: ")
            
            if user_input.lower() in ['quit', 'exit']:
                print(" Bot: Goodbye! Have a great day!")
                break
            
            response = self.get_response(user_input)
            print(f"🤖 Bot: {response}")
            print("-" * 50)

# ==========================================
# MAIN EXECUTION
# ==========================================
if __name__ == "__main__":
    # Initialize and run the chatbot
    bot = NLPChatbot(intents)
    bot.chat()