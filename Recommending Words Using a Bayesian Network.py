import pandas as pd
import numpy as np
import random
from collections import defaultdict, Counter
from datetime import datetime, timedelta
from flask import Flask, render_template, request, jsonify
import networkx as nx

# --- FLASK APP SETUP ---
app = Flask(__name__)

# -------------------------------------------------------------
# 1. DATA SIMULATION + CORPUS
# -------------------------------------------------------------

CORPUS = [
    # --- ORIGINAL CORE PHRASES (Cleaned) ---
    "valve substitution belt spz", "valve substitution belt xpz",
    "fan disassembly cleaning", "fan disassembly lubrication",
    "motor replacement oil change", "motor replacement belt spz",
    "motor replacement filter", "filter replacement 1",
    "filter replacement 2", "limpeza cilindro humidificador", 
    "limpeza cilindro ventilador", "substituição correia spz",
    "substituição correia xpz", "substituição correia spa",
    "disassembly fan", "cleaning fan",

    # --- EXPANDED PHRASES (Cleaned & Strengthened) ---
    "pump seal replacement routine", "check valve leakage high pressure",
    "lubrication circulating pump bearing", "recalibrating flow meter sensor 3",
    "adjusting pressure relief valve 1", "chiller deep cleaning yearly",
    "condenser fan motor inspection", "liquid coolant level top up",
    "motor bearing noise diagnosis", "rewiring faulty control circuit",
    "coupling alignment critical motor", "conveyor chain tension adjustment",
    "replacement worn roller set", "check damaged proximity sensor",
    "gearbox oil flush refill", "drive shaft runout measurement",
    "replace damaged power cable section", "circuit breaker trip test weekly",
    "switchboard infrared thermal scan", "install new temperature probe",
    "plc module firmware update", "hmi screen touch calibration",

    # --- NEW: PHRASES ADDED FOR FIRST-WORD COVERAGE (Cleaned) ---
    "seal inspection pump 4", 
    "gearbox overheating investigation",
    "switchboard thermal scanning due",
    "drive system coupling check",
    "replacement broken window",
    "inspection hmi screen",
    "liquid spill cleanup required",
    "coupling bolt tightening required",
]

TRAIN_END_DATE = datetime(2024, 1, 1)

def create_sample_wos(corpus, count, start_date, end_date):
    """Creates random synthetic Work Orders."""
    wos = []
    days_range = (end_date - start_date).days
    for _ in range(count):
        desc = random.choice(corpus)
        date = start_date + timedelta(days=random.randint(0, days_range))
        wos.append((date, desc))
    return sorted(wos, key=lambda x: x[0])

TRAIN_WOS = create_sample_wos(CORPUS, 500, datetime(2023, 1, 1), TRAIN_END_DATE)

# -------------------------------------------------------------
# 2. DATA PREPROCESSING (Algorithm 1)
# -------------------------------------------------------------

"""
-----------------------------------------------------------------
ALGORITHM 1: DATA PREPROCESSING & BIGRAM GENERATION
-----------------------------------------------------------------
Input: Work orders
Output: First word counts, bigram counts, max sentence length

Steps:
1. Clean text (lowercase + remove stopwords)
2. Tokenize the sentences
3. Build CPT components: 
     - First-word frequency table
     - Bigram frequency table
4. Return these for Bayesian model training
-----------------------------------------------------------------
"""

def preprocess_and_generate_bigrams(wos):
    cleaned_sentences = []
    stopwords = set(["and","a","an","the","de","do","da","e","com","o","as","is","of","to","in"])

    for date, description in wos:
        tokens = description.lower().split()
        filtered_tokens = [token for token in tokens if token not in stopwords]
        if len(filtered_tokens) > 1:
            cleaned_sentences.append(filtered_tokens)

    bigram_counts = defaultdict(Counter)
    max_length = max(len(s) for s in cleaned_sentences) if cleaned_sentences else 0

    # Build bigrams
    for sentence in cleaned_sentences:
        for i in range(len(sentence) - 1):
            bigram = (sentence[i], sentence[i+1])
            bigram_counts[i + 1][bigram] += 1
            
    first_word_counts = Counter(s[0] for s in cleaned_sentences)
    return first_word_counts, bigram_counts, max_length

initial_first_words, initial_bigram_counts, max_states = preprocess_and_generate_bigrams(TRAIN_WOS)

vocabulary = set()
for _, counts in initial_bigram_counts.items():
    for bigram in counts:
        vocabulary.update(bigram)
vocabulary.update(initial_first_words.keys())
VOCAB_SIZE = len(vocabulary)

# -------------------------------------------------------------
# 3. BAYESIAN NETWORK MODEL (Algorithms 2, 3, 4)
# -------------------------------------------------------------

class BayesianNetworkModel:
    def __init__(self, first_words, bigram_counts, max_states, vocab_size):
        self.first_word_counts = first_words
        self.bigram_counts = bigram_counts
        self.max_states = max_states
        self.VOCAB_SIZE = vocab_size
        self.history = defaultdict(list)

        # CPT generation = Algorithm 2
        self.cpts = self._calculate_cpts()

    # ---------------------------------------------------------
    # ALGORITHM 2: CPT CALCULATION (TRAINING THE BAYES NETWORK)
    # ---------------------------------------------------------
    """
    -------------------------------------------------------------
    ALGORITHM 2: CPT CALCULATION (Conditional Probability Table)
    -------------------------------------------------------------
    Input:
      - first word counts
      - bigram counts
    Output:
      - CPTs for P(W1) and P(Wi | W(i-1))

    Steps:
      1. Laplace smoothing applied to avoid zero probabilities
      2. Generate CPT for first word P(W1)
      3. Generate CPT for each bigram:
         P(next_word | previous_word)
      4. Return a dictionary of CPTs
    -------------------------------------------------------------
    """
    def _calculate_cpts(self):
        cpts = defaultdict(dict)

        # CPT for first word: P(W1)
        total_first_words = sum(self.first_word_counts.values())
        if total_first_words > 0:
            for word, count in self.first_word_counts.items():
                prob = (count + 1) / (total_first_words + self.VOCAB_SIZE)
                cpts[1][(None, word)] = prob

        # Dummy CPT to fix FW placement
        if total_first_words > 0:
            for word_tuple, prob_value in cpts[1].items():
                cpts[0][("FIRST_WORD_PLACEHOLDER", word_tuple[1])] = prob_value

        # CPT for bigrams: P(Wi | W(i-1))
        for pos, counts in self.bigram_counts.items():
            parent_counts = Counter(bigram[0] for bigram in counts.keys())
            for (prev_word, current_word), count in counts.items():
                parent_count = parent_counts[prev_word]
                prob = (count + 1) / (parent_count + self.VOCAB_SIZE)
                cpts[pos][(prev_word, current_word)] = prob
        return cpts

    # ---------------------------------------------------------
    # ALGORITHM 3: PREDICTING NEXT WORD (INFERENCE)
    # ---------------------------------------------------------
    """
    -------------------------------------------------------------
    ALGORITHM 3: WORD PREDICTION (Inference)
    -------------------------------------------------------------
    Input: 
      - Current word
      - Position
    Output:
      - Top-k most probable next words

    Steps:
      1. Identify correct CPT based on position
      2. Search for all P(next_word | current_word)
      3. Sort by probability
      4. Return top-k words
    -------------------------------------------------------------
    """
    def recommend_next_word(self, current_word, current_pos, top_k=5, force_full_search=False):

        if current_word == "FIRST_WORD_PLACEHOLDER":
            start_pos = 0
        else:
            start_pos = current_pos + 1
        
        if start_pos not in self.cpts:
            return []

        candidates = []
        
        for (prev_word, next_word), prob in self.cpts[start_pos].items():
            if prev_word == current_word:
                candidates.append((next_word, prob))

        candidates.sort(key=lambda x: x[1], reverse=True)

        return candidates if force_full_search else candidates[:top_k]

    # ---------------------------------------------------------
    # Sentence probability & Graph (Support functions)
    # ---------------------------------------------------------
    def calculate_sentence_probability(self, words):
        total_log_prob = 0.0
        if not words: return 0.0

        w1 = words[0]
        p_w1 = self.cpts.get(1, {}).get((None, w1), 1e-15)
        total_log_prob += np.log(p_w1)

        for i in range(1, len(words)):
            w_prev = words[i-1]
            w_curr = words[i]
            pos = i + 1
            p_cond = self.cpts.get(pos, {}).get((w_prev, w_curr), 1e-15)
            total_log_prob += np.log(p_cond)

        return total_log_prob

    def generate_sentence_graph(self, words):
        nodes, links = [], []
        for i, word in enumerate(words):
            nodes.append({"id": word, "group": i+1, "label": f"W{i+1}: {word}"})
        for i in range(len(words)-1):
            prev_word = words[i]
            next_word = words[i+1]
            pos = i + 2
            prob = self.cpts.get(pos, {}).get((prev_word, next_word), 0.0)
            links.append({
                "source": prev_word,
                "target": next_word,
                "value": prob,
                "label": f"P({next_word}|{prev_word})={prob:.4f}"
            })
        return {"nodes": nodes, "links": links}

    # ---------------------------------------------------------
    # ALGORITHM 4: USER FEEDBACK ADAPTATION
    # ---------------------------------------------------------
    """
    -------------------------------------------------------------
    ALGORITHM 4: USER FEEDBACK LEARNING (Model Adaptation)
    -------------------------------------------------------------
    Input:
      - Sentence completed by the user
      - Date of entry
    Output:
      - Updated CPT values

    Steps:
      1. Compute time-based reward (0.1 to 0.9)
      2. Increase probability of selected words:
           - Update first word count
           - Update bigram counts
      3. Recalculate CPTs (Algorithm 2)
      4. Model becomes more likely to suggest similar sentences
    -------------------------------------------------------------
    """

    def calculate_time_based_reward(self, chosen_sentence, current_date):
        key = " ".join(chosen_sentence)
        last = self.history.get(key, [None])[-1]
        if last is None: return 0.1

        delta_days = (current_date - last).days
        if delta_days == 0: return 0.9
        elif delta_days < 7: return 0.6
        elif delta_days < 30: return 0.3
        else: return 0.1

    def reconfigure_state_distribution(self, chosen_words, current_date):
        reward = self.calculate_time_based_reward(chosen_words, current_date)
        self.history[" ".join(chosen_words)].append(current_date)

        # Update first word
        max_freq_s1 = max(self.first_word_counts.values()) if self.first_word_counts else 1
        self.first_word_counts[chosen_words[0]] += int(reward * max_freq_s1)

        # Update bigrams
        for i in range(len(chosen_words)-1):
            prev_word = chosen_words[i]
            pos = i + 1
            if pos not in self.bigram_counts:
                self.bigram_counts[pos] = Counter()
            max_freq_si = max(self.bigram_counts[pos].values()) if self.bigram_counts[pos] else 1
            bigram = (prev_word, chosen_words[i+1])
            self.bigram_counts[pos][bigram] += int(reward * max_freq_si)

        # Recalculate CPTs (Algorithm 2)
        self.cpts = self._calculate_cpts()

# -------------------------------------------------------------
# 4. INITIALIZE MODEL
# -------------------------------------------------------------
bn_model = BayesianNetworkModel(initial_first_words, initial_bigram_counts, max_states, VOCAB_SIZE)
KNOWN_VOCAB = vocabulary

# -------------------------------------------------------------
# 5. FLASK ROUTES (UI + API)
# -------------------------------------------------------------

@app.route('/')
def index():
    abstract_text = (
        "Asset management involves..."
    )
    return render_template('index.html', abstract=abstract_text)

@app.route('/predict', methods=['POST'])
def predict():
    data = request.get_json()
    input_text = data.get('text', '').lower()
    
    words = input_text.split()
    if not words:
        return jsonify({'suggestions': []})

    if input_text.endswith(' '):
        context_word = words[-1]
        partial_word = ""
        current_pos = len(words) - 1
        force_search = False
    else:
        partial_word = words[-1]
        context_word = words[-2] if len(words) > 1 else "FIRST_WORD_PLACEHOLDER"
        current_pos = len(words) - 2
        force_search = True

    suggestions = bn_model.recommend_next_word(
        context_word,
        current_pos,
        top_k=10,
        force_full_search=force_search
    )

    if partial_word:
        suggestions = [(w, p) for w, p in suggestions if w.startswith(partial_word)]

    formatted = [{'word': w, 'prob': f'{p*100:.2f}%'} for w, p in suggestions[:5]]

    return jsonify({'suggestions': formatted})

@app.route('/feedback', methods=['POST'])
def handle_feedback():
    data = request.get_json()
    final_text = data.get('text', '').lower().strip()
    if not final_text:
        return jsonify({'status': 'No text'})

    chosen_words = final_text.split()

    unknown_count = sum(1 for w in chosen_words if w not in KNOWN_VOCAB)
    if unknown_count / len(chosen_words) > 0.2:
        prob = bn_model.calculate_sentence_probability(chosen_words)
        return jsonify({
            'status': 'Adaptation Rejected: Too many unknown words',
            'initial_prob': f'{prob:.8f}',
            'new_prob': 'N/A',
            'graph': bn_model.generate_sentence_graph(chosen_words)
        })

    current_date = datetime.now()
    initial_prob = bn_model.calculate_sentence_probability(chosen_words)
    bn_model.reconfigure_state_distribution(chosen_words, current_date)
    new_prob = bn_model.calculate_sentence_probability(chosen_words)

    return jsonify({
        'status': 'Model adapted successfully',
        'initial_prob': f'{initial_prob:.8f}',
        'new_prob': f'{new_prob:.8f}',
        'graph': bn_model.generate_sentence_graph(chosen_words)
    })

if __name__ == '__main__':
    print("--- Initial Bayesian Network Model Trained ---")
    print(f"Total training phrases: {len(TRAIN_WOS)}")
    print(f"Vocabulary Size: {VOCAB_SIZE}")
    print("Visit http://127.0.0.1:5000/")
    app.run(debug=True, use_reloader=False)







