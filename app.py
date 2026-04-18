import streamlit as st
import pandas as pd
import numpy as np
import scipy.sparse
import sklearn.metrics as skm
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import warnings
warnings.filterwarnings('ignore')

st.set_page_config(
    page_title="CineAI — Movie Recommender",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Rajdhani:wght@400;600;700&family=Inter:wght@300;400;500;600&display=swap');

:root {
    --prime-blue:   #00A8E1;
    --prime-dark:   #0F171E;
    --prime-card:   #1A242F;
    --prime-hover:  #253240;
    --prime-border: #233143;
    --prime-text:   #F1F1F1;
    --prime-muted:  #8197A4;
    --prime-gold:   #F5C518;
    --prime-green:  #1DB954;
    --prime-red:    #E5484D;
}

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
    background-color: var(--prime-dark);
    color: var(--prime-text);
}
.stApp { background: linear-gradient(160deg, #0F171E 0%, #111B26 50%, #0D1520 100%); }
#MainMenu, header, footer { visibility: hidden; }

[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0D1520 0%, #111B26 100%);
    border-right: 1px solid var(--prime-border);
}
[data-testid="stSidebar"] * { color: var(--prime-text) !important; }

.prime-header {
    background: linear-gradient(90deg, #0F171E 0%, #0D2137 60%, #00354F 100%);
    border-bottom: 2px solid var(--prime-blue);
    padding: 18px 32px;
    margin: -1rem -1rem 2rem -1rem;
}
.prime-logo {
    font-family: 'Rajdhani', sans-serif;
    font-size: 2rem;
    font-weight: 700;
    color: var(--prime-blue);
    letter-spacing: 2px;
    text-shadow: 0 0 30px rgba(0,168,225,0.4);
}
.prime-badge {
    background: var(--prime-blue);
    color: #fff;
    font-size: 0.65rem;
    font-weight: 700;
    padding: 3px 10px;
    border-radius: 99px;
    letter-spacing: 1px;
    text-transform: uppercase;
    margin-left: 8px;
    vertical-align: middle;
}
.prime-subtitle {
    font-size: 0.8rem;
    color: var(--prime-muted);
    letter-spacing: 3px;
    text-transform: uppercase;
    margin-top: 2px;
}

.metric-card {
    background: var(--prime-card);
    border: 1px solid var(--prime-border);
    border-radius: 12px;
    padding: 20px 24px;
    text-align: center;
    position: relative;
    overflow: hidden;
    transition: all 0.2s ease;
}
.metric-card::before {
    content: '';
    position: absolute;
    top: 0; left: 0; right: 0;
    height: 3px;
    background: linear-gradient(90deg, var(--prime-blue), transparent);
}
.metric-card:hover { border-color: var(--prime-blue); box-shadow: 0 8px 24px rgba(0,168,225,0.15); }
.metric-value {
    font-family: 'Rajdhani', sans-serif;
    font-size: 2.2rem;
    font-weight: 700;
    color: var(--prime-blue);
    line-height: 1;
}
.metric-label {
    font-size: 0.75rem;
    color: var(--prime-muted);
    text-transform: uppercase;
    letter-spacing: 1.5px;
    margin-top: 6px;
}

.section-header {
    font-family: 'Rajdhani', sans-serif;
    font-size: 1.3rem;
    font-weight: 700;
    color: var(--prime-text);
    letter-spacing: 1px;
    border-left: 3px solid var(--prime-blue);
    padding-left: 12px;
    margin: 2rem 0 1rem 0;
}

.movie-card {
    background: var(--prime-card);
    border: 1px solid var(--prime-border);
    border-radius: 10px;
    padding: 12px 16px;
    margin-bottom: 7px;
    display: flex;
    align-items: center;
    gap: 12px;
    transition: all 0.2s ease;
}
.movie-card:hover { background: var(--prime-hover); border-color: var(--prime-blue); transform: translateX(4px); }
.movie-rank { font-family: 'Rajdhani', sans-serif; font-size: 1.4rem; font-weight: 700; color: var(--prime-blue); min-width: 30px; opacity: 0.6; }
.movie-title { font-size: 0.92rem; font-weight: 500; color: var(--prime-text); flex: 1; }
.movie-year { font-size: 0.72rem; color: var(--prime-muted); margin-top: 2px; }
.star-badge { background: rgba(245,197,24,0.15); color: var(--prime-gold); border: 1px solid rgba(245,197,24,0.3); border-radius: 6px; padding: 2px 8px; font-size: 0.72rem; font-weight: 600; }

.stTabs [data-baseweb="tab-list"] { background: var(--prime-card); border-radius: 10px; padding: 4px; border: 1px solid var(--prime-border); gap: 4px; }
.stTabs [data-baseweb="tab"] { background: transparent; color: var(--prime-muted); border-radius: 8px; font-size: 0.85rem; font-weight: 500; padding: 8px 18px; border: none; }
.stTabs [aria-selected="true"] { background: var(--prime-blue) !important; color: white !important; }

.stButton > button { background: var(--prime-blue); color: white; border: none; border-radius: 8px; font-weight: 600; font-size: 0.9rem; padding: 10px 24px; width: 100%; transition: all 0.2s; }
.stButton > button:hover { background: #0090C5; box-shadow: 0 4px 16px rgba(0,168,225,0.35); transform: translateY(-1px); }

.stSelectbox > div > div, .stNumberInput > div > div > input { background: var(--prime-card) !important; border: 1px solid var(--prime-border) !important; border-radius: 8px !important; color: var(--prime-text) !important; }
.stSlider > div > div > div { background: var(--prime-blue) !important; }

.info-box { background: rgba(0,168,225,0.08); border: 1px solid rgba(0,168,225,0.25); border-radius: 10px; padding: 14px 18px; font-size: 0.88rem; color: var(--prime-text); margin: 8px 0; }
.warn-box { background: rgba(245,197,24,0.08); border: 1px solid rgba(245,197,24,0.25); border-radius: 10px; padding: 14px 18px; font-size: 0.88rem; color: #F5C518; margin: 8px 0; }

::-webkit-scrollbar { width: 5px; }
::-webkit-scrollbar-track { background: var(--prime-dark); }
::-webkit-scrollbar-thumb { background: var(--prime-border); border-radius: 3px; }
::-webkit-scrollbar-thumb:hover { background: var(--prime-blue); }
</style>
""", unsafe_allow_html=True)

PLOTLY_THEME = dict(
    paper_bgcolor='rgba(0,0,0,0)',
    plot_bgcolor='rgba(0,0,0,0)',
    font=dict(color='#F1F1F1', family='Inter'),
    xaxis=dict(gridcolor='#233143', zerolinecolor='#233143', linecolor='#233143'),
    yaxis=dict(gridcolor='#233143', zerolinecolor='#233143', linecolor='#233143'),
    colorway=['#00A8E1','#F5C518','#1DB954','#E5484D','#B083F0','#F97316'],
    margin=dict(l=20, r=20, t=40, b=20),
)
PRIME_COLORS = ['#00A8E1','#0090C5','#006E99','#004F70','#F5C518','#1DB954']

# ── DATA LOADING ──
@st.cache_data(show_spinner=False)
def load_data():
    movies  = pd.read_csv('Movies.csv', converters={'Year-Of-Release': lambda x: pd.to_numeric(x, errors='coerce')})
    movies.dropna(subset=['Year-Of-Release'], inplace=True)
    movies['Year-Of-Release'] = movies['Year-Of-Release'].astype(int)
    ratings = pd.read_csv('Ratings.csv').dropna()
    ratings['Movie-Rating'] = ratings['Movie-Rating'].astype(int)
    users   = pd.read_csv('Users.csv').dropna()
    return movies, ratings, users

@st.cache_data(show_spinner=False)
def build_combined(ratings, movies, users):
    combined = pd.merge(ratings, movies, on='Movie-ID')
    combined = pd.merge(combined, users, on='User-ID')
    combined = combined.drop('Year-Of-Release', axis=1)
    combined = combined[['User-ID','Movie-Rating','Movie-ID','Movie-Title','Num-Ratings','Avg-Rating']]
    mid_dict = {mid: i for i, mid in enumerate(combined['Movie-ID'].unique())}
    combined['Movie-ID-Key'] = combined['Movie-ID'].map(mid_dict)
    return combined, mid_dict

@st.cache_resource(show_spinner=False)
def build_matrix(_combined):
    return scipy.sparse.coo_matrix((
        _combined['Movie-Rating'],
        (_combined['User-ID'], _combined['Movie-ID-Key'])
    ))

# ── KB RECOMMENDER ──
def kb_recommend(combined, movies, matrix, user_id, top_n=10):
    try:
        sims = skm.pairwise.cosine_similarity(matrix.getrow(user_id), matrix).ravel()
        sims[user_id] = 0
        sim_users  = sims.argsort()[::-1][:5]
        sim_scores = sims[sim_users]
        movie_ids  = combined.loc[combined['User-ID'].isin(sim_users), 'Movie-ID']
        recs = movies[movies['Movie-ID'].isin(movie_ids)].drop_duplicates('Movie-ID').head(top_n)
        return recs, sim_users, sim_scores
    except:
        return pd.DataFrame(), [], []

# ── RL AGENT ──
class QLearningAgent:
    def __init__(self, n_actions, lr=0.1, gamma=0.9, epsilon=0.1):
        self.q_table  = np.zeros((1, n_actions))
        self.lr, self.gamma, self.epsilon = lr, gamma, epsilon
        self.n_actions = n_actions

    def choose_action(self):
        if np.random.rand() < self.epsilon:
            return np.random.randint(self.n_actions)
        return int(np.argmax(self.q_table[0]))

    def learn(self, action, reward):
        cq = self.q_table[0, action]
        mq = np.max(self.q_table[0])
        self.q_table[0, action] += self.lr * (reward + self.gamma * mq - cq)

@st.cache_resource(show_spinner=False)
def train_agent(movies_tuple, ratings_tuple, user_id, n_episodes=3000):
    movies_list = list(movies_tuple)
    ratings_df  = pd.DataFrame(ratings_tuple, columns=['User-ID','Movie-ID','Movie-Rating'])
    user_r      = ratings_df[ratings_df['User-ID'] == user_id]
    rating_map  = dict(zip(user_r['Movie-ID'], user_r['Movie-Rating']))

    agent = QLearningAgent(len(movies_list))
    hist  = []
    for _ in range(n_episodes):
        action   = agent.choose_action()
        movie_id = movies_list[action]
        r        = rating_map.get(movie_id, 0)
        reward   = int((r / 5) * 100) if r > 0 else 0
        agent.learn(action, reward)
        hist.append(reward)
    return agent, hist

def rl_recommend(agent, movies_list, movies_df, rated_ids, top_n=10):
    qv = agent.q_table[0].copy()
    for i, mid in enumerate(movies_list):
        if mid in rated_ids:
            qv[i] = -np.inf
    top_i    = np.argsort(qv)[::-1][:top_n]
    top_mids = [movies_list[i] for i in top_i]
    top_qv   = [qv[i] for i in top_i]
    recs = movies_df[movies_df['Movie-ID'].isin(top_mids)].copy()
    recs['Q-Value'] = recs['Movie-ID'].map({movies_list[i]: qv[i] for i in top_i})
    return recs.sort_values('Q-Value', ascending=False), top_qv

# ── HEADER ──
st.markdown("""
<div class="prime-header">
  <div class="prime-logo">🎬 CineAI <span class="prime-badge">Prime</span></div>
  <div class="prime-subtitle">Intelligent Movie Recommendation System &nbsp;·&nbsp; Knowledge-Based &amp; Reinforcement Learning</div>
</div>
""", unsafe_allow_html=True)

# ── LOAD ──
with st.spinner("Loading dataset..."):
    try:
        movies, ratings, users = load_data()
        combined, mid_dict     = build_combined(ratings, movies, users)
        matrix                 = build_matrix(combined)
        data_ok = True
    except FileNotFoundError as e:
        st.markdown(f'<div class="warn-box">⚠️ <strong>Files not found.</strong> Place Movies.csv, Ratings.csv, Users.csv next to app.py.<br>{e}</div>', unsafe_allow_html=True)
        st.stop()

# ── SIDEBAR ──
with st.sidebar:
    st.markdown('<div class="section-header">⚙️ Controls</div>', unsafe_allow_html=True)
    mode = st.radio("Mode", ["🧠 Knowledge-Based", "🤖 Reinforcement Learning", "📊 Analytics"], index=0)
    st.markdown("---")
    active = combined['User-ID'].value_counts()
    active = active[active >= 3].index.tolist()
    user_id = st.selectbox("Select User ID", options=active[:200], index=0)
    top_n   = st.slider("Recommendations", 5, 20, 10)
    st.markdown("---")
    st.markdown(f"""<div class="info-box">
    🎬 <strong>{len(movies):,}</strong> Movies<br>
    ⭐ <strong>{len(ratings):,}</strong> Ratings<br>
    👤 <strong>{len(users):,}</strong> Users<br>
    📅 <strong>{movies['Year-Of-Release'].min()}–{movies['Year-Of-Release'].max()}</strong>
    </div>""", unsafe_allow_html=True)

# ── METRICS ──
cols = st.columns(5)
for col, val, label in zip(cols, [
    f"{len(movies):,}", f"{len(ratings):,}", f"{len(users):,}",
    f"{ratings['Movie-Rating'].mean():.2f}★", f"{movies['Year-Of-Release'].max()}"
], ["Total Movies","Total Ratings","Unique Users","Avg Rating","Latest Year"]):
    with col:
        st.markdown(f'<div class="metric-card"><div class="metric-value">{val}</div><div class="metric-label">{label}</div></div>', unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# ═══════════════════════════════════════════
# MODE: KNOWLEDGE-BASED
# ═══════════════════════════════════════════
if mode == "🧠 Knowledge-Based":
    st.markdown('<div class="section-header">🧠 Knowledge-Based Collaborative Filtering</div>', unsafe_allow_html=True)
    cl, cr = st.columns([1, 1.6], gap="large")

    with cl:
        st.markdown(f'<div class="info-box"><strong>How it works:</strong><br>Finds the 5 most similar users to User <strong>{user_id}</strong> using Cosine Similarity on the User–Movie rating matrix, then recommends movies those users rated highly.</div>', unsafe_allow_html=True)

        if st.button("🎯 Get Recommendations"):
            with st.spinner("Finding similar users..."):
                recs, su, ss = kb_recommend(combined, movies, matrix, user_id, top_n)
            st.session_state.update({'kb_recs': recs, 'sim_users': su, 'sim_scores': ss})

        if 'kb_recs' in st.session_state:
            recs = st.session_state['kb_recs']
            if not recs.empty:
                st.markdown('<div class="section-header">🎬 Recommended Movies</div>', unsafe_allow_html=True)
                for i, (_, r) in enumerate(recs.iterrows(), 1):
                    st.markdown(f'''<div class="movie-card">
                        <div class="movie-rank">#{i}</div>
                        <div><div class="movie-title">{r["Movie-Title"]}</div>
                        <div class="movie-year">{int(r["Year-Of-Release"])} · ID: {r["Movie-ID"]}</div></div>
                        </div>''', unsafe_allow_html=True)
            else:
                st.markdown('<div class="warn-box">⚠️ No recommendations found. Try a different user.</div>', unsafe_allow_html=True)

    with cr:
        user_hist = ratings[ratings['User-ID'] == user_id]
        if not user_hist.empty:
            # Rating distribution
            fig1 = px.histogram(user_hist, x='Movie-Rating', nbins=5,
                                title=f"User {user_id} — Rating Distribution",
                                color_discrete_sequence=['#00A8E1'])
            fig1.update_layout(**PLOTLY_THEME, height=230, bargap=0.12, title_font_size=13)
            fig1.update_traces(marker_line_color='#0F171E', marker_line_width=2)
            st.plotly_chart(fig1, use_container_width=True)

            # Similarity scores
            if 'sim_scores' in st.session_state and len(st.session_state['sim_scores']) > 0:
                sd = pd.DataFrame({
                    'Similar User': [f"User {u}" for u in st.session_state['sim_users']],
                    'Cosine Similarity': st.session_state['sim_scores']
                })
                fig2 = px.bar(sd, x='Cosine Similarity', y='Similar User', orientation='h',
                              title='Top 5 Similar Users — Cosine Similarity',
                              color='Cosine Similarity',
                              color_continuous_scale=['#004F70','#00A8E1','#F5C518'])
                fig2.update_layout(**PLOTLY_THEME, height=260, title_font_size=13,
                                   coloraxis_showscale=False)
                st.plotly_chart(fig2, use_container_width=True)

            # User movie history table
            user_movies = pd.merge(user_hist, movies, on='Movie-ID')[['Movie-Title','Year-Of-Release','Movie-Rating']].sort_values('Movie-Rating', ascending=False)
            fig3 = px.bar(user_movies.head(15), x='Movie-Rating', y='Movie-Title',
                          orientation='h', title=f'User {user_id} — Highest Rated Movies',
                          color='Movie-Rating',
                          color_continuous_scale=['#E5484D','#F5C518','#1DB954'])
            fig3.update_layout(**PLOTLY_THEME, height=320, title_font_size=13,
                               coloraxis_showscale=False)
            st.plotly_chart(fig3, use_container_width=True)
        else:
            st.markdown('<div class="warn-box">⚠️ No rating history found for this user.</div>', unsafe_allow_html=True)

# ═══════════════════════════════════════════
# MODE: REINFORCEMENT LEARNING
# ═══════════════════════════════════════════
elif mode == "🤖 Reinforcement Learning":
    st.markdown('<div class="section-header">🤖 Q-Learning Reinforcement Learning Recommender</div>', unsafe_allow_html=True)
    cl, cr = st.columns([1, 1.6], gap="large")

    movies_list = movies['Movie-ID'].tolist()
    user_r      = ratings[ratings['User-ID'] == user_id]
    rated_ids   = set(user_r['Movie-ID'].tolist())

    with cl:
        st.markdown(f'<div class="info-box"><strong>How it works:</strong><br>A Q-Learning agent trains over <strong>3,000 episodes</strong>. State = User {user_id} · Action = recommend a movie · Reward = normalized rating (0–100). The agent learns which movies maximize expected reward.</div>', unsafe_allow_html=True)

        if st.button("🚀 Train Agent & Recommend"):
            with st.spinner("Training Q-Learning agent (3,000 episodes)..."):
                r_tuple = tuple(map(tuple, ratings[['User-ID','Movie-ID','Movie-Rating']].values.tolist()))
                agent, rh = train_agent(tuple(movies_list), r_tuple, user_id)
                rl_recs, qv = rl_recommend(agent, movies_list, movies, rated_ids, top_n)
            st.session_state.update({'rl_recs': rl_recs, 'rh': rh, 'rl_qv': qv})

        if 'rl_recs' in st.session_state and not st.session_state['rl_recs'].empty:
            st.markdown('<div class="section-header">🎬 RL Recommended Movies</div>', unsafe_allow_html=True)
            for i, (_, r) in enumerate(st.session_state['rl_recs'].iterrows(), 1):
                q = r.get('Q-Value', 0)
                st.markdown(f'''<div class="movie-card">
                    <div class="movie-rank">#{i}</div>
                    <div style="flex:1"><div class="movie-title">{r["Movie-Title"]}</div>
                    <div class="movie-year">{int(r["Year-Of-Release"])} · ID: {r["Movie-ID"]}</div></div>
                    <span class="star-badge">Q: {q:.1f}</span>
                    </div>''', unsafe_allow_html=True)

    with cr:
        if 'rh' in st.session_state:
            rh = st.session_state['rh']
            roll = pd.Series(rh).rolling(100).mean()

            fig_r = go.Figure()
            fig_r.add_trace(go.Scatter(y=rh, mode='lines', name='Episode Reward',
                                       line=dict(color='#233143', width=1), opacity=0.5))
            fig_r.add_trace(go.Scatter(y=roll, mode='lines', name='100-ep Avg',
                                       line=dict(color='#00A8E1', width=2.5)))
            fig_r.update_layout(**PLOTLY_THEME, height=270,
                                 title='Q-Learning Training — Reward per Episode',
                                 title_font_size=13,
                                 xaxis_title='Episode', yaxis_title='Reward',
                                 legend=dict(orientation='h', y=-0.25))
            st.plotly_chart(fig_r, use_container_width=True)

            # Q-value bar chart
            qv = [v for v in st.session_state['rl_qv'] if v > -np.inf]
            if qv:
                fig_q = px.bar(x=list(range(1, len(qv)+1)), y=qv,
                               title='Q-Values of Top Recommended Movies',
                               labels={'x': 'Rank', 'y': 'Q-Value'},
                               color=qv,
                               color_continuous_scale=['#004F70','#00A8E1','#F5C518'])
                fig_q.update_layout(**PLOTLY_THEME, height=240, title_font_size=13,
                                    coloraxis_showscale=False)
                st.plotly_chart(fig_q, use_container_width=True)

            # Reward histogram
            fig_rh2 = px.histogram(x=rh, nbins=30,
                                   title='Reward Distribution Across Episodes',
                                   color_discrete_sequence=['#F5C518'])
            fig_rh2.update_layout(**PLOTLY_THEME, height=220, title_font_size=13,
                                   bargap=0.1, xaxis_title='Reward', yaxis_title='Count')
            st.plotly_chart(fig_rh2, use_container_width=True)
        else:
            st.markdown('<div class="info-box" style="text-align:center;padding:50px">Click <strong>Train Agent &amp; Recommend</strong> to start.</div>', unsafe_allow_html=True)

# ═══════════════════════════════════════════
# MODE: ANALYTICS
# ═══════════════════════════════════════════
elif mode == "📊 Analytics":
    st.markdown('<div class="section-header">📊 Dataset Analytics &amp; Correlations</div>', unsafe_allow_html=True)

    t1, t2, t3, t4, t5 = st.tabs(["⭐ Ratings","🎬 Movies","👤 Users","🔗 Correlations","📅 Timeline"])

    # ── RATINGS ──
    with t1:
        c1, c2 = st.columns(2)
        with c1:
            fig = px.histogram(ratings, x='Movie-Rating', nbins=5,
                               title='Overall Rating Distribution', color_discrete_sequence=['#00A8E1'])
            fig.update_layout(**PLOTLY_THEME, height=300, bargap=0.1, title_font_size=13)
            fig.update_traces(marker_line_color='#0F171E', marker_line_width=2)
            st.plotly_chart(fig, use_container_width=True)
        with c2:
            rp = ratings['Movie-Rating'].value_counts().sort_index()
            fig = px.pie(values=rp.values, names=[f"★{i}" for i in rp.index],
                         title='Rating Share by Star', color_discrete_sequence=PRIME_COLORS, hole=0.5)
            fig.update_layout(**PLOTLY_THEME, height=300, title_font_size=13)
            fig.update_traces(textposition='outside', textinfo='percent+label')
            st.plotly_chart(fig, use_container_width=True)

        top_m = (ratings.groupby('Movie-ID')['Movie-Rating']
                 .agg(count='count', mean='mean').reset_index()
                 .merge(movies[['Movie-ID','Movie-Title']], on='Movie-ID')
                 .sort_values('count', ascending=False).head(20))
        fig = px.bar(top_m, x='Movie-Title', y='count', color='mean',
                     color_continuous_scale=['#004F70','#00A8E1','#F5C518'],
                     title='Top 20 Most Rated Movies',
                     labels={'count': 'Number of Ratings', 'mean': 'Avg Rating'})
        fig.update_layout(**PLOTLY_THEME, height=360, title_font_size=13, xaxis_tickangle=-40)
        st.plotly_chart(fig, use_container_width=True)

    # ── MOVIES ──
    with t2:
        c1, c2 = st.columns(2)
        decade_df = movies.copy()
        decade_df['Decade'] = (decade_df['Year-Of-Release'] // 10) * 10
        with c1:
            dc = decade_df.groupby('Decade').size().reset_index(name='Count')
            fig = px.bar(dc, x='Decade', y='Count', title='Movies by Decade',
                         color='Count', color_continuous_scale=['#004F70','#00A8E1','#F5C518'])
            fig.update_layout(**PLOTLY_THEME, height=300, title_font_size=13, coloraxis_showscale=False)
            st.plotly_chart(fig, use_container_width=True)
        with c2:
            md = pd.merge(ratings, movies, on='Movie-ID')
            md['Decade'] = (md['Year-Of-Release'] // 10) * 10
            da = md.groupby('Decade')['Movie-Rating'].mean().reset_index()
            fig = px.line(da, x='Decade', y='Movie-Rating', title='Avg Rating by Decade',
                          markers=True, color_discrete_sequence=['#00A8E1'])
            fig.update_layout(**PLOTLY_THEME, height=300, title_font_size=13, yaxis_title='Avg Rating')
            fig.update_traces(line_width=2.5, marker_size=7)
            st.plotly_chart(fig, use_container_width=True)

        wr = (ratings.groupby('Movie-ID')['Movie-Rating']
              .agg(count='count', mean='mean').reset_index())
        wr = wr[wr['count'] >= 10].merge(movies[['Movie-ID','Movie-Title','Year-Of-Release']], on='Movie-ID')
        wr = wr.sort_values('mean', ascending=False).head(15)
        fig = px.bar(wr, x='mean', y='Movie-Title', orientation='h',
                     title='Top 15 Highest Rated Movies (min 10 ratings)',
                     color='mean', color_continuous_scale=['#004F70','#00A8E1','#F5C518'],
                     labels={'mean': 'Avg Rating', 'Movie-Title': ''})
        fig.update_layout(**PLOTLY_THEME, height=450, title_font_size=13, coloraxis_showscale=False)
        st.plotly_chart(fig, use_container_width=True)

    # ── USERS ──
    with t3:
        c1, c2 = st.columns(2)
        with c1:
            fig = px.histogram(users, x='Num-Ratings', nbins=40,
                               title='User Activity — Ratings Given', color_discrete_sequence=['#00A8E1'])
            fig.update_layout(**PLOTLY_THEME, height=300, title_font_size=13, bargap=0.05)
            st.plotly_chart(fig, use_container_width=True)
        with c2:
            fig = px.histogram(users, x='Avg-Rating', nbins=20,
                               title='User Behaviour — Average Rating Given', color_discrete_sequence=['#F5C518'])
            fig.update_layout(**PLOTLY_THEME, height=300, title_font_size=13, bargap=0.05)
            st.plotly_chart(fig, use_container_width=True)

        tu = users.sort_values('Num-Ratings', ascending=False).head(20)
        fig = px.bar(tu, x='User-ID', y='Num-Ratings', color='Avg-Rating',
                     color_continuous_scale=['#E5484D','#F5C518','#1DB954'],
                     title='Top 20 Most Active Users',
                     labels={'Num-Ratings': 'Ratings Given', 'Avg-Rating': 'Avg ★'})
        fig.update_layout(**PLOTLY_THEME, height=320, title_font_size=13)
        st.plotly_chart(fig, use_container_width=True)

    # ── CORRELATIONS ──
    with t4:
        ms = (ratings.groupby('Movie-ID')['Movie-Rating']
              .agg(rating_count='count', avg_rating='mean', rating_std='std')
              .reset_index().merge(movies[['Movie-ID','Year-Of-Release']], on='Movie-ID'))
        ms['rating_std'] = ms['rating_std'].fillna(0)

        c1, c2 = st.columns(2)
        with c1:
            fig = px.scatter(ms, x='rating_count', y='avg_rating',
                             title='Rating Count vs Avg Rating (per Movie)',
                             color='avg_rating', opacity=0.6,
                             color_continuous_scale=['#E5484D','#F5C518','#1DB954'],
                             labels={'rating_count': 'Num Ratings', 'avg_rating': 'Avg Rating'})
            fig.update_layout(**PLOTLY_THEME, height=300, title_font_size=13, coloraxis_showscale=False)
            st.plotly_chart(fig, use_container_width=True)
        with c2:
            fig = px.scatter(ms, x='Year-Of-Release', y='avg_rating',
                             title='Release Year vs Avg Rating',
                             color='rating_count', opacity=0.6,
                             color_continuous_scale=['#004F70','#00A8E1','#F5C518'],
                             labels={'avg_rating': 'Avg Rating', 'rating_count': 'Count'})
            fig.update_layout(**PLOTLY_THEME, height=300, title_font_size=13)
            st.plotly_chart(fig, use_container_width=True)

        corr = ms[['avg_rating','rating_count','rating_std','Year-Of-Release']].corr()
        fig = px.imshow(corr, text_auto='.2f',
                        color_continuous_scale=['#E5484D','#0F171E','#00A8E1'],
                        title='Correlation Heatmap — Movie Features', zmin=-1, zmax=1)
        fig.update_layout(**PLOTLY_THEME, height=360, title_font_size=13)
        fig.update_traces(textfont_size=13)
        st.plotly_chart(fig, use_container_width=True)

        c1, c2 = st.columns(2)
        with c1:
            fig = px.scatter(users, x='Num-Ratings', y='Avg-Rating',
                             title='User: Num Ratings vs Avg Rating',
                             color='Avg-Rating', opacity=0.5,
                             color_continuous_scale=['#E5484D','#F5C518','#1DB954'])
            fig.update_layout(**PLOTLY_THEME, height=300, title_font_size=13, coloraxis_showscale=False)
            st.plotly_chart(fig, use_container_width=True)
        with c2:
            uc = users[['Num-Ratings','Avg-Rating']].corr()
            fig = px.imshow(uc, text_auto='.3f',
                            color_continuous_scale=['#E5484D','#0F171E','#00A8E1'],
                            title='User Feature Correlation', zmin=-1, zmax=1)
            fig.update_layout(**PLOTLY_THEME, height=300, title_font_size=13)
            st.plotly_chart(fig, use_container_width=True)

    # ── TIMELINE ──
    with t5:
        ys = (pd.merge(ratings, movies, on='Movie-ID')
              .groupby('Year-Of-Release')['Movie-Rating']
              .agg(count='count', mean='mean').reset_index().sort_values('Year-Of-Release'))

        fig = make_subplots(rows=2, cols=1, shared_xaxes=True,
                            subplot_titles=('Ratings Count per Release Year', 'Avg Rating per Release Year'),
                            vertical_spacing=0.12)
        fig.add_trace(go.Bar(x=ys['Year-Of-Release'], y=ys['count'],
                             marker_color='#00A8E1', name='Count', opacity=0.8), row=1, col=1)
        fig.add_trace(go.Scatter(x=ys['Year-Of-Release'], y=ys['mean'],
                                 mode='lines+markers',
                                 line=dict(color='#F5C518', width=2),
                                 marker=dict(size=5), name='Avg Rating'), row=2, col=1)
        fig.update_layout(**PLOTLY_THEME, height=500,
                          title_text='Rating Timeline by Movie Release Year',
                          title_font_size=13)
        fig.update_xaxes(gridcolor='#233143')
        fig.update_yaxes(gridcolor='#233143')
        st.plotly_chart(fig, use_container_width=True)

        mpy = movies.groupby('Year-Of-Release').size().reset_index(name='Count')
        fig = px.area(mpy, x='Year-Of-Release', y='Count',
                      title='Movies Released Per Year', color_discrete_sequence=['#00A8E1'])
        fig.update_layout(**PLOTLY_THEME, height=280, title_font_size=13)
        fig.update_traces(fill='tozeroy', fillcolor='rgba(0,168,225,0.12)', line_width=2)
        st.plotly_chart(fig, use_container_width=True)
