import streamlit as st
import pandas as pd
import numpy as np
import joblib
import networkx as nx
from pyvis.network import Network
import streamlit.components.v1 as components
import os
import re
import random
import urllib.parse

st.set_page_config(
    page_title="Movie Similarity Graph",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
    /* Main Background */
    .stApp {
        background: linear-gradient(135deg, #0a0e27 0%, #1a1d3a 100%);
    }
    
    /* Headers */
    h1 {
        color: #ff4b4b;
        text-shadow: 0 0 20px rgba(255, 75, 75, 0.5);
        font-weight: 700;
        letter-spacing: 1px;
    }
    h2, h3, h4 {
        color: #fafafa;
        font-weight: 600;
    }
    
    /* Sidebar */
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #1e1e2e 0%, #2d2d44 100%);
        border-right: 1px solid #3a3a52;
    }
    
    /* Buttons */
    .stButton > button {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        border: none;
        border-radius: 12px;
        padding: 12px 24px;
        font-weight: 600;
        transition: all 0.3s ease;
        box-shadow: 0 4px 15px rgba(102, 126, 234, 0.4);
    }
    
    .stButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 6px 20px rgba(102, 126, 234, 0.6);
    }
    
    /* Selectbox */
    .stSelectbox > div > div {
        background-color: #2d2d44;
        border: 1px solid #3a3a52;
        border-radius: 10px;
    }
    
    /* Metrics */
    [data-testid="stMetricValue"] {
        font-size: 24px;
        color: #667eea;
        font-weight: 700;
    }
    
    /* Info Box */
    .element-container div[data-testid="stMarkdownContainer"] div[data-testid="stMarkdown"] {
        background: rgba(102, 126, 234, 0.1);
        padding: 10px;
        border-radius: 8px;
    }
    
    /* Movie Cards Enhancement */
    .movie-card {
        background: linear-gradient(135deg, #2d2d44 0%, #3a3a52 100%);
        border: 1px solid #4a4a62;
        border-radius: 12px;
        padding: 16px;
        margin-bottom: 12px;
        transition: all 0.3s ease;
        box-shadow: 0 4px 10px rgba(0, 0, 0, 0.3);
    }
    
    .movie-card:hover {
        transform: translateX(5px);
        box-shadow: 0 6px 15px rgba(102, 126, 234, 0.4);
        border-color: #667eea;
    }
    
    /* Graph Container */
    iframe {
        border-radius: 15px;
        border: 2px solid #3a3a52;
        box-shadow: 0 8px 25px rgba(0, 0, 0, 0.4);
    }
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_models():
    current_dir = os.path.dirname(os.path.abspath(__file__))
    model_path = os.path.join(current_dir, '..', 'models')
    
    try:
        model_knn = joblib.load(os.path.join(model_path, 'model_knn.pkl'))
        movie_user_matrix = joblib.load(os.path.join(model_path, 'movie_user_matrix.pkl'))
        final_movies_meta = joblib.load(os.path.join(model_path, 'final_movies_meta.pkl'))
        movie_titles = joblib.load(os.path.join(model_path, 'movie_titles.pkl'))
        return model_knn, movie_user_matrix, final_movies_meta, movie_titles
    except FileNotFoundError as e:
        st.error(f"Error loading models: {e}")
        return None, None, None, []
    except Exception as e:
        st.error(f"Unexpected error loading models: {e}")
        return None, None, None, []

try:
    model_knn, movie_user_matrix, final_movies_meta, movie_titles = load_models()
    
    if movie_titles is None:
        movie_titles = []
    elif not isinstance(movie_titles, list):
        movie_titles = list(movie_titles)
        
except Exception as e:
    st.error(f"Critical error during initialization: {e}")
    model_knn, movie_user_matrix, final_movies_meta, movie_titles = None, None, None, []

def extract_year(title):
    match = re.search(r'\((\d{4})\)', title)
    return match.group(1) if match else "N/A"

def clean_title(title):
    return re.sub(r'\s*\(\d{4}\)', '', title)

def get_external_links(title):
    query = urllib.parse.quote(title)
    google_url = f"https://www.google.com/search?q={query}+movie"
    youtube_url = f"https://www.youtube.com/results?search_query={query}+trailer"
    return google_url, youtube_url

def get_recommendations(movie_title, n_neighbors=10, genre_filters=None):
    matches = final_movies_meta[final_movies_meta['title'] == movie_title]
    if matches.empty:
        return None
    
    movie_idx = matches.index[0]
    
    try:
        matrix_loc = final_movies_meta.index.get_loc(movie_idx)
    except KeyError:
        return None

    fetch_k = 50 if genre_filters else n_neighbors + 1
    distances, indices = model_knn.kneighbors(movie_user_matrix[matrix_loc], n_neighbors=fetch_k)
    
    recommendations = []
    for i in range(1, len(indices[0])):
        idx = indices[0][i]
        dist = distances[0][i]
        neighbor_meta = final_movies_meta.iloc[idx]
        
        movie_genres = str(neighbor_meta['genres']).split('|')
        if genre_filters:
            if not any(g in genre_filters for g in movie_genres):
                continue

        full_title = str(neighbor_meta['title'])
        
        recommendations.append({
            'title': clean_title(full_title),
            'year': extract_year(full_title),
            'genres': str(neighbor_meta['genres']).replace('|', ' • '),
            'distance': float(dist),
            'similarity': float(1 - dist)
        })
        
        if len(recommendations) >= n_neighbors:
            break
        
    return recommendations

def create_pyvis_graph(center_movie, recommendations):
    net = Network(
        height="650px", 
        width="100%", 
        bgcolor="#0a0e27",
        font_color="#ffffff",
        select_menu=False,
        filter_menu=False,
    )
    
    net.set_options("""
    {
        "physics": {
            "enabled": true,
            "barnesHut": {
                "gravitationalConstant": -4000,
                "centralGravity": 0.4,
                "springLength": 180,
                "springConstant": 0.04,
                "damping": 0.95,
                "avoidOverlap": 0.2
            },
            "stabilization": {
                "enabled": true,
                "iterations": 100,
                "fit": true
            }
        },
        "interaction": {
            "hover": true,
            "tooltipDelay": 100,
            "zoomView": true,
            "dragView": true,
            "navigationButtons": true,
            "keyboard": {
                "enabled": true
            }
        },
        "nodes": {
            "shape": "dot",
            "font": {
                "size": 14,
                "face": "Tahoma",
                "strokeWidth": 3,
                "strokeColor": "#0a0e27"
            },
            "borderWidth": 2,
            "shadow": {
                "enabled": true,
                "color": "rgba(0,0,0,0.5)",
                "size": 10,
                "x": 3,
                "y": 3
            }
        },
        "edges": {
            "smooth": {
                "enabled": true,
                "type": "continuous",
                "roundness": 0.5
            },
            "shadow": {
                "enabled": true,
                "color": "rgba(0,0,0,0.3)",
                "size": 5,
                "x": 2,
                "y": 2
            }
        }
    }
    """)
    
    center_real = clean_title(center_movie)
    net.add_node(
        center_movie, 
        label=center_real, 
        color={
            'background': '#ff4b4b',
            'border': '#ff6b6b',
            'highlight': {
                'background': '#ff6b6b',
                'border': '#ff8b8b'
            }
        },
        size=40, 
        title=f"{center_movie} is Selected Movie",
        font={'size': 18, 'face': 'Tahoma', 'bold': True}
    )
    
    for i, rec in enumerate(recommendations):
        movie = rec['title']
        dist = rec['distance']
        sim = rec['similarity']
        
        if sim > 0.7:
            node_color = {'background': '#00e676', 'border': '#00c853'}
        elif sim > 0.5:
            node_color = {'background': '#00b4d8', 'border': '#0096c7'}
        else:
            node_color = {'background': '#48cae4', 'border': '#90e0ef'}
        
        weight = max(1, sim * 20)
        
        hover_text = (
            f"{movie}"
            f"Year: {rec['year']}"
            f"Genres: {rec['genres']}"
            f"{rec['similarity']*100:.1f}% Match"
        )


        
        net.add_node(
            movie, 
            label=movie, 
            color=node_color,
            size=25 + (sim * 15),
            title=hover_text,
            font={'size': 12, 'face': 'Tahoma'}
        )
        
        edge_color = f"rgba({int(102*sim)}, {int(126*sim)}, 234, {0.3 + sim*0.5})"
        net.add_edge(
            center_movie, 
            movie, 
            value=weight,
            color=edge_color,
            title=f"Similarity: {sim*100:.1f}%",
            smooth={'type': 'curvedCW', 'roundness': 0.2}
        )
    
    return net

if 'movie_selectbox' not in st.session_state:
    if movie_titles and len(movie_titles) > 0:
        default_movie = "Toy Story (1995)" if "Toy Story (1995)" in movie_titles else movie_titles[0]
        st.session_state['movie_selectbox'] = default_movie

def surprise_me():
    current_genres = st.session_state.get("genre_multiselect", [])
    
    if current_genres and final_movies_meta is not None:
        matches = final_movies_meta[
            final_movies_meta['genres'].apply(
                lambda x: any(g in current_genres for g in str(x).split('|'))
            )
        ]
        valid_titles = matches['title'].tolist()
    else:
        valid_titles = movie_titles
        
    if valid_titles:
        st.session_state['movie_selectbox'] = random.choice(valid_titles)

with st.sidebar:
    st.markdown("### 🕸️ Graph Controls")
    
    st.button(
        "🎲 Surprise Me!", 
        on_click=surprise_me, 
        type="primary", 
        use_container_width=True
    )
    
    st.markdown("---")
    
    n_neighbors = st.slider(
        "🔗 Max Connections", 
        min_value=3, 
        max_value=20, 
        value=8,
        help="Number of similar movies to display"
    )
    
    if final_movies_meta is not None:
        all_genres = sorted(list(set([
            g for sublist in final_movies_meta['genres'].str.split('|').tolist() 
            for g in sublist if g != '(no genres listed)'
        ])))
        
        selected_genres = st.multiselect(
            "🏷️ Filter by Genre", 
            all_genres, 
            default=[], 
            key="genre_multiselect",
            help="Filter movies by specific genres"
        )
    else:
        selected_genres = []
    
    st.markdown("---")
    
    st.markdown("### 📊 Dataset Stats")
    col_s1, col_s2 = st.columns(2)
    with col_s1:
        st.metric("👥 Users", "138K", delta="Active")
    with col_s2:
        st.metric("⭐ Ratings", "20M", delta="Interactions")
    
    if movie_titles:
        st.metric("🎬 Movies", f"{len(movie_titles):,}")
    
    st.info("🤖 Powered by **KNN** Algorithm\n📊 **MovieLens 20M** Dataset")
    
    st.markdown("---")
    st.caption("💡 **Tip:** Hover over nodes for details\n🖱️ Drag to explore the network")

st.title("🎬 Movie Similarity Network Graph")
st.caption("✨ Discover connections between movies based on 20 million user interactions")

if model_knn is None or movie_titles is None:
    st.error("🚨 **Model files not found!** Please ensure all model files are in the correct directory.")
    st.info("Expected files: `model_knn.pkl`, `movie_user_matrix.pkl`, `final_movies_meta.pkl`, `movie_titles.pkl`")
else:
    if selected_genres:
        filtered_meta = final_movies_meta[
            final_movies_meta['genres'].apply(
                lambda x: any(g in selected_genres for g in str(x).split('|'))
            )
        ]
        available_movies = filtered_meta['title'].tolist()
    else:
        available_movies = movie_titles

    if not available_movies:
        st.warning(f"⚠️ No movies found matching the selected genres: **{', '.join(selected_genres)}**")
        st.info("💡 Try selecting different genres or clear the filter")
        selected_movie = None
    else:
        if st.session_state.get('movie_selectbox') not in available_movies:
            st.session_state['movie_selectbox'] = available_movies[0]

        selected_movie = st.selectbox(
            "🔍 Search for a movie:",
            options=available_movies,
            key="movie_selectbox",
            help="Type to search or scroll to browse"
        )

    if selected_movie:
        with st.spinner('🔄 Building similarity network...'):
            recommendations = get_recommendations(selected_movie, n_neighbors, selected_genres)
        
        if recommendations:
            col_graph, col_details = st.columns([7, 3])
            
            with col_graph:
                st.markdown("### 🌐 Interactive Network Visualization")
                
                net = create_pyvis_graph(selected_movie, recommendations)
                
                try:
                    path = "/tmp" if os.path.exists("/tmp") else "."
                    graph_path = os.path.join(path, "pyvis_graph.html")
                    net.save_graph(graph_path)
                    
                    with open(graph_path, 'r', encoding='utf-8') as f:
                        source_code = f.read()
                    
                    components.html(source_code, height=670, scrolling=False)
                    
                except Exception as e:
                    st.error(f"❌ Graph rendering error: {e}")

            with col_details:
                st.markdown(f"### 💡 Top {len(recommendations)} Similar Movies")
                
                if selected_genres:
                    st.caption(f"🏷️ Filtered by: **{', '.join(selected_genres)}**")
                
                st.markdown("---")
                
                for i, rec in enumerate(recommendations, 1):
                    google_link, yt_link = get_external_links(rec['title'] + " " + rec['year'])
                    
                    score_color = "#00e676" if rec['similarity'] > 0.7 else "#00b4d8" if rec['similarity'] > 0.5 else "#48cae4"
                    
                    st.markdown(f"""
                    <div class="movie-card" style="
                        border-left: 4px solid {score_color};
                        position: relative;">
                        <div style="position: absolute; top: 10px; right: 10px; background: rgba(0,0,0,0.5); padding: 2px 8px; border-radius: 12px; font-size: 11px; color: #aaa;">
                            #{i}
                        </div>
                        <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 8px;">
                            <h4 style="margin: 0; color: #fff; font-size: 15px; max-width: 70%;">{rec['title']}</h4>
                            <span style="background: rgba(255,255,255,0.1); padding: 3px 8px; border-radius: 6px; font-size: 11px; color: #ccc;">📅 {rec['year']}</span>
                        </div>
                        <div style="margin-top: 6px; font-size: 11px; color: #aaa;">
                            🎭 {rec['genres']}
                        </div>
                        <div style="margin: 10px 0; height: 6px; background: rgba(255,255,255,0.1); border-radius: 3px; overflow: hidden;">
                            <div style="width: {rec['similarity']*100}%; height: 100%; background: linear-gradient(90deg, {score_color} 0%, {score_color}aa 100%); border-radius: 3px;"></div>
                        </div>
                        <div style="display: flex; justify-content: space-between; align-items: center;">
                            <span style="font-size: 13px; font-weight: bold; color: {score_color};">
                                ✨ {rec['similarity']*100:.1f}% Match
                            </span>
                            <div style="display: flex; gap: 8px;">
                                <a href="{google_link}" target="_blank" style="text-decoration: none; background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); color: white; padding: 5px 12px; border-radius: 12px; font-size: 10px; font-weight: 600;">
                                    🔍 Info
                                </a>
                                <a href="{yt_link}" target="_blank" style="text-decoration: none; background: linear-gradient(135deg, #ff0000 0%, #cc0000 100%); color: white; padding: 5px 12px; border-radius: 12px; font-size: 10px; font-weight: 600;">
                                    ▶ Trailer
                                </a>
                            </div>
                        </div>
                    </div>
                    """, unsafe_allow_html=True)
                    
                    st.markdown("<div style='height: 8px;'></div>", unsafe_allow_html=True)

        else:
            st.warning("⚠️ **No similar movies found**")
            if selected_genres:
                st.info(f"Try removing the genre filter: **{', '.join(selected_genres)}**")
            else:
                st.info("This movie might be an outlier in the dataset")

st.markdown("---")
st.caption("🎓 Built with Streamlit • PyVis • scikit-learn | 📊 Data: MovieLens 20M")