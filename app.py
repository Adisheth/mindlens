# ─────────────────────────────────────────────────────────────────────────────
#  MindLens · app.py  (v3 — login + popup + fixed model)
# ─────────────────────────────────────────────────────────────────────────────
from flask import Flask, render_template, request, session, jsonify, redirect, url_for
import pickle, json, os, re
from datetime import datetime
from model_utils import EnsembleModel

app = Flask(__name__)
app.secret_key = 'mindlens-secret-key-2024'

BASE = os.path.dirname(__file__)
model      = pickle.load(open(os.path.join(BASE,'model.pkl'),'rb'))
vectorizer = pickle.load(open(os.path.join(BASE,'tfidf_vectorizer.pkl'),'rb'))
with open(os.path.join(BASE,'model_stats.json')) as f:
    MODEL_STATS = json.load(f)

# ── In-memory user store (no DB needed) ──────────────────────────────────────
# Format: { username: { password, history:[], created } }
USERS = {}

# ── Positive/Negative markers (must match train_model.py) ────────────────────
POSITIVE = ['happy','grateful','excited','loved','peaceful','joyful','amazing',
            'wonderful','great','awesome','blessed','thankful','proud','motivated',
            'calm','better','hopeful','cheerful','content','pleased','delighted']
NEGATIVE  = ['hopeless','worthless','empty','numb','exhausted','miserable','suicidal',
             'desperate','lonely','guilty','ashamed','failure','depressed','anxious',
             'useless','helpless','trapped','broken','meaningless','pointless']

def augment(text):
    if not isinstance(text, str): return text
    w = text.lower().split()
    dep = sum(1 for x in w if x in NEGATIVE)
    pos = sum(1 for x in w if x in POSITIVE)
    r = text
    r += (' STRONGDEP' * min(dep*3, 9))
    r += (' STRONGPOS' * min(pos*3, 9))
    return r

# ── FEATURE 5: Privacy ────────────────────────────────────────────────────────
PII_PATTERNS = [
    (r'\b[\w.+-]+@[\w-]+\.[a-zA-Z]{2,}\b', '[EMAIL]'),
    (r'\b(?:\+91[-\s]?)?\d{5}[-\s]?\d{5}\b', '[PHONE]'),
    (r'\b\d{10}\b', '[PHONE]'),
]
def redact_pii(text):
    original = text
    for pat, rep in PII_PATTERNS:
        text = re.sub(pat, rep, text, flags=re.IGNORECASE)
    return text, (text != original)

# ── FEATURE 4: Multi-factor ───────────────────────────────────────────────────
EMOTION_LEXICON = {
    'hopeless':-4,'suicidal':-5,'worthless':-4,'empty':-3,'numb':-3,
    'exhausted':-3,'miserable':-4,'desperate':-3,'alone':-2,'lonely':-2,
    'anxious':-2,'afraid':-2,'scared':-2,'sad':-2,'cry':-1,'tears':-1,
    'tired':-1,'worse':-1,'hate':-2,'guilty':-2,'ashamed':-2,'failure':-3,
    'hopeful':3,'happy':3,'grateful':4,'excited':3,'loved':4,'calm':2,
    'peaceful':3,'joyful':4,'better':2,'improving':3,'progress':2,
    'confident':3,'proud':3,'motivated':3,
}
COPING_WORDS    = ['therapy','meditat','exercise','journal','walk','yoga','friend','family','help','support','breathe']
ISOLATION_WORDS = ['alone','nobody','isolated','invisible','unloved','unwanted','burden']
CRISIS_WORDS    = ['suicid','kill myself','no reason to live','give up on life','cant go on','not worth living']

def multi_factor(text):
    words = text.lower().split()
    n = max(len(words),1)
    raw = sum(EMOTION_LEXICON.get(w,0) for w in words)
    snorm = max(-1.0, min(1.0, raw/n*8))
    coping_hits = list(set(w for w in words for c in COPING_WORDS if c in w))[:5]
    iso_hits    = list(set(w for w in words for i in ISOLATION_WORDS if i in w))[:5]
    crisis      = any(c in text.lower() for c in CRISIS_WORDS)
    negs        = sum(1 for w in words if w in ("not","never","don't","doesn't","won't","can't","no"))
    found       = [(w, EMOTION_LEXICON[w]) for w in words if w in EMOTION_LEXICON]
    dominant    = max(found, key=lambda x: abs(x[1]), default=('neutral',0))
    return {
        'sentiment_norm':  round(snorm,3),
        'sentiment_pct':   round((snorm+1)/2*100,1),
        'coping_hits':     coping_hits,
        'has_coping':      len(coping_hits)>0,
        'iso_hits':        iso_hits,
        'isolation_score': min(len(iso_hits),5),
        'crisis_flag':     crisis,
        'negations':       negs,
        'dominant_emotion':dominant[0],
        'word_count':      len(words),
        'length_pct':      min(len(words)/80*100,100),
    }

# ── FEATURE 3: XAI ───────────────────────────────────────────────────────────
def explain(data, n=10):
    features = vectorizer.get_feature_names_out()
    arr = data.toarray()[0]
    top_idx = arr.argsort()[::-1]
    result = []
    for i in top_idx:
        if arr[i]>0 and len(result)<n:
            w = features[i]
            if w not in ('STRONGDEP','STRONGPOS','DEPMARKER','POSMARKER'):
                result.append({'word':w,'weight':round(float(arr[i]),4),'pct':round(float(arr[i])*100,2)})
    return result

# ── FEATURE 2: Personalized recs ─────────────────────────────────────────────
RESOURCES = [
    ('iCall (TISS)','9152987821','Mon–Sat 8am–10pm'),
    ('NIMHANS Helpline','080-46110007','24/7'),
    ('Vandrevala Foundation','1860-2662-345','24/7'),
]

FRIENDLY_HIGH_RISK = [
    {"icon":"💙","title":"You're not alone","body":"It takes real courage to share how you feel. Many people have been exactly where you are and found their way through — and so can you."},
    {"icon":"🤝","title":"Talk to someone you trust","body":"You don't have to figure this out alone. Reach out to a friend, family member, or anyone who makes you feel safe. Even a short conversation can help."},
    {"icon":"🌱","title":"One small step is enough","body":"You don't have to fix everything today. Just one tiny action — a glass of water, a short walk, or texting someone — can shift how you feel."},
    {"icon":"📞","title":"Professional support is available","body":"Talking to a counsellor or therapist is a sign of strength, not weakness. They're trained specifically to help you feel better."},
    {"icon":"🕯️","title":"This feeling is temporary","body":"Even when it feels permanent, emotional pain does pass. Your brain is in a difficult state right now — but it won't always feel this way."},
]

def personalized_recs(confidence, factors, history):
    recs = []
    if factors['crisis_flag'] or confidence >= 80:
        recs.append({'type':'crisis','icon':'🆘','text':'You may be in crisis. Please reach out immediately.','resources':RESOURCES})
    if len(history)>=3:
        recent_avg = sum(h['probability'] for h in history[-3:])/3
        if confidence < recent_avg-8:
            recs.append({'type':'positive','icon':'📈','text':f"Risk improved ~{round(recent_avg-confidence,1)}% vs your recent average. Keep going!"})
        elif confidence > recent_avg+8:
            recs.append({'type':'warning','icon':'⚠️','text':f"Score rose {round(confidence-recent_avg,1)}% above recent average. What changed today?"})
    if factors['has_coping']:
        recs.append({'type':'positive','icon':'✅','text':f"Coping strategies detected ({', '.join(factors['coping_hits'][:3])}). You're actively managing."})
    if factors['isolation_score']>=2:
        recs.append({'type':'action','icon':'🤝','text':"Isolation language detected. Text one person today — even 'hey' is enough."})
    if confidence < 40:
        recs += [
            {'type':'tip','icon':'😴','text':"Consistent 7–9hr sleep is the #1 predictor of next-day mood."},
            {'type':'tip','icon':'🏃','text':"A 20-min outdoor walk reduces cortisol by up to 15%."},
            {'type':'tip','icon':'🌿','text':"Box breathing: inhale 4s → hold 4s → exhale 4s → hold 4s."},
        ]
    elif confidence < 70:
        recs += [
            {'type':'tip','icon':'💬','text':"Talk to someone you trust. You don't have to explain everything."},
            {'type':'tip','icon':'🎵','text':"Build a 'calm' playlist for difficult moments."},
            {'type':'tip','icon':'📱','text':"Try Wysa or InnerHour — free mental health apps available in India."},
        ]
    else:
        recs += [
            {'type':'action','icon':'👨‍⚕️','text':"Consider booking a session with a licensed psychologist."},
            {'type':'action','icon':'🏥','text':"If you feel unsafe right now, please go to your nearest emergency room."},
        ]
    if factors['word_count']<15:
        recs.append({'type':'tip','icon':'✍️','text':"Short entry — try writing more. Richer text gives better insight."})
    return recs[:6]

def classify(c):
    if c<40:  return 'Low Risk',     '#10b981','low'
    if c<70:  return 'Moderate Risk','#f59e0b','moderate'
    return          'High Risk',     '#ef4444','high'

# ── FEATURE 1: Trend tracking ─────────────────────────────────────────────────
def get_user_history():
    user = session.get('user')
    if user and user in USERS:
        return USERS[user]['history']
    return session.get('history',[])

def push_history(entry):
    user = session.get('user')
    if user and user in USERS:
        USERS[user]['history'].append(entry)
        if len(USERS[user]['history'])>100:
            USERS[user]['history'] = USERS[user]['history'][-100:]
    else:
        h = session.get('history',[])
        h.append(entry)
        session['history'] = h[-30:]

def trend_stats(history):
    if not history: return {}
    probs  = [h['probability'] for h in history]
    chart  = []
    for i,h in enumerate(history):
        window = probs[max(0,i-3):i+1]
        chart.append({'label':h['time'],'raw':h['probability'],'avg':round(sum(window)/len(window),1)})
    streak = 0
    for h in reversed(history):
        if h['risk_level']=='low': streak+=1
        else: break
    return {
        'chart':chart,'total':len(history),
        'avg':round(sum(probs)/len(probs),1),
        'best':round(min(probs),1),'worst':round(max(probs),1),
        'low_days':sum(1 for h in history if h['risk_level']=='low'),
        'streak':streak,
    }

def analyze(text):
    clean, pii = redact_pii(text)
    aug_text   = augment(clean)
    vec        = vectorizer.transform([aug_text])
    conf       = round(float(model.predict_proba(vec)[0][1])*100, 2)
    risk,color,lvl = classify(conf)
    factors    = multi_factor(clean)
    xai        = explain(vec)
    history    = get_user_history()
    recs       = personalized_recs(conf, factors, history)
    ts         = trend_stats(history)
    push_history({'probability':conf,'risk_level':lvl,
                  'time':datetime.now().strftime('%H:%M'),
                  'date':datetime.now().strftime('%d %b'),
                  'word_count':factors['word_count'],
                  'sentiment':factors['sentiment_norm']})
    friendly_cards = FRIENDLY_HIGH_RISK if lvl == 'high' else []
    return {
        'probability':conf,'risk':risk,'color':color,'risk_level':lvl,
        'factors':factors,'xai_words':xai,'recs':recs,'friendly_cards':friendly_cards,
        'trend_stats':ts,'history':get_user_history(),
        'pii_found':pii,'model_stats':MODEL_STATS,
    }

# ── Auth helpers ──────────────────────────────────────────────────────────────
def current_user():
    return session.get('user')

def logged_in():
    return 'user' in session and session['user'] in USERS

# ── Routes ────────────────────────────────────────────────────────────────────
@app.route('/')
def home():
    if not logged_in():
        return redirect(url_for('login'))
    h = get_user_history()
    return render_template('index.html', result=None, text='',
        history=h, trend_stats=trend_stats(h), model_stats=MODEL_STATS,
        username=current_user())

@app.route('/login', methods=['GET','POST'])
def login():
    error = None
    if request.method == 'POST':
        action   = request.form.get('action')
        username = request.form.get('username','').strip().lower()
        password = request.form.get('password','').strip()
        if not username or not password:
            error = 'Please enter both username and password.'
        elif action == 'register':
            if username in USERS:
                error = 'Username already taken. Please choose another.'
            elif len(password) < 4:
                error = 'Password must be at least 4 characters.'
            else:
                USERS[username] = {'password':password,'history':[],'created':datetime.now().strftime('%d %b %Y')}
                session['user'] = username
                return redirect(url_for('home'))
        elif action == 'login':
            if username not in USERS or USERS[username]['password'] != password:
                error = 'Incorrect username or password.'
            else:
                session['user'] = username
                return redirect(url_for('home'))
    return render_template('login.html', error=error)

@app.route('/logout')
def logout():
    session.pop('user', None)
    return redirect(url_for('login'))

@app.route('/predict', methods=['POST'])
def predict():
    if not logged_in():
        return redirect(url_for('login'))
    text = request.form.get('text','').strip()
    if not text:
        h = get_user_history()
        return render_template('index.html', result=None, text='',
            history=h, trend_stats=trend_stats(h), model_stats=MODEL_STATS,
            username=current_user())
    r = analyze(text)
    return render_template('index.html', result=r, text=text,
        history=r['history'], trend_stats=r['trend_stats'],
        model_stats=MODEL_STATS, username=current_user())

@app.route('/clear', methods=['POST'])
def clear():
    user = session.get('user')
    if user and user in USERS:
        USERS[user]['history'] = []
    else:
        session.pop('history', None)
    return jsonify({'ok':True})

@app.route('/api/history')
def api_history():
    return jsonify(get_user_history())

if __name__ == '__main__':
    app.run(debug=True, port=5000)
