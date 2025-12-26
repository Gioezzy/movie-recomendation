# 🎬 Graph-Based Movie Recommender

![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=Streamlit&logoColor=white)
![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Scikit-Learn](https://img.shields.io/badge/scikit--learn-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-150458?style=for-the-badge&logo=pandas&logoColor=white)

A powerful and interactive movie recommendation system that visualizes movie similarities using a dynamic network graph. Powered by **K-Nearest Neighbors (KNN)** and **MovieLens 20M** dataset, this application lets you explore connections between movies in a stunning visual interface.

## ✨ Features

- **🌐 Interactive Network Graph**: Visualize how movies are connected. Nodes represent movies, and edges represent their similarity strength. Drag, zoom, and explore the connections!
- **🤖 Machine Learning Powered**: Uses **KNN (K-Nearest Neighbors)** and Cosine Similarity to find the most relevant recommendations based on user interactions and metadata.
- **🎯 Smart Filtering**:
  - **Genre Filter**: Narrow down recommendations to specific genres (Action, Romance, Sci-Fi, etc.).
  - **Search**: Fuzzy search capabilities to find your favorite movies instantly.
- **🎲 Surprise Me**: Not sure what to watch? Let the generic randomizer pick a movie for you.
- **� Rich Movie Cards**:
  - Similarity Score
  - Release Year & Genres
  - Direct links to **Google Search** and **YouTube Trailers**
- **🎨 Premium UI**: A sleek, dark-themed interface built with custom CSS for an immersive experience.

## 🛠️ Tech Stack

- **Frontend**: [Streamlit](https://streamlit.io/) (Python-based web app framework)
- **Visualization**: [PyVis](https://pyvis.readthedocs.io/) (Interactive network graphs)
- **Machine Learning**: Scikit-learn (KNN algorithm)
- **Data Processing**: Pandas, NumPy
- **Backend/Utilities**: Joblib (Model persistence), NetworkX

## 📂 Project Structure

```bash
├── app/
│   ├── graph_app.py          # Main Streamlit application
│   └── lib/                  # Helper modules (if any)
├── data/
│   └── movie.csv             # Movie dataset
│   └── rating.csv            # Rating dataset
├── models/
│   ├── model_knn.pkl         # Trained KNN model
│   ├── movie_user_matrix.pkl # User-Movie interaction matrix
│   ├── final_movies_meta.pkl # Metadata (titles, genres, etc.)
│   └── movie_titles.pkl      # List of valid movie titles
├── notebooks/                # Jupyter Notebooks for analysis
├── requirements.txt          # Python dependencies
└── README.md                 # Project documentation
```

## 🚀 Getting Started

### Prerequisites

- Python 3.8+
- Git

### 📥 Data Source

**Important:** The dataset and trained models are too large to be included in this repository.

1.  **Download the Dataset from Kaggle**:
    [Link to Kaggle Dataset](https://www.kaggle.com/datasets/ayberkural/movielens-movie-csv-and-rating-csv) *(Coming Soon)*
    
    *   Place `movie.csv` and `rating.csv` in the `data/` directory.

2.  **Generate Models**:
    Run the notebook `notebooks/01_model_build.ipynb` to generate the `.pkl` files in the `models/` directory.

### Installation

1.  **Clone the repository**
    ```bash
    git clone https://github.com/Gioezzy/movie-recomendation.git
    cd movie-recomendation
    ```

2.  **Create a Virtual Environment (Recommended)**
    ```bash
    python -m venv venv
    
    # Windows
    venv\Scripts\activate
    
    # macOS/Linux
    source venv/bin/activate
    ```

3.  **Install Dependencies**
    ```bash
    pip install -r requirements.txt
    ```

4.  **Verify Model Files**
    Ensure that the trained model files (`.pkl`) are present in the `models/` directory. If they are missing, you may need to run the notebooks in `notebooks/` to generate them.

### Running the App

Run the application using Streamlit:

```bash
streamlit run app/graph_app.py
```

Open your browser to the URL shown in the terminal (usually `http://localhost:8501`).

## 🧠 How It Works

1.  **Data Loading**: The app loads the pre-computed sparse matrix (`movie_user_matrix`) and the KNN model.
2.  **Recommendation**: When you select a movie, the KNN model identifies the 'k' nearest neighbors in the high-dimensional feature space.
3.  **Graph Construction**: 
    - The selected movie becomes the central node (Red).
    - Recommendations become connected nodes.
    - Colors indicate similarity strength (Green > 70%, Blue > 50%, etc.).
    - Physics simulation arranges the nodes dynamically to reveal clusters and relationships.

## 🤝 Contributing

Contributions are always welcome!
1.  Fork the repository.
2.  Create your feature branch (`git checkout -b feature/NewFeature`).
3.  Commit your changes (`git commit -m 'Add some NewFeature'`).
4.  Push to the branch (`git push origin feature/NewFeature`).
5.  Open a Pull Request.

## 📝 License

Distributed under the MIT License. See `LICENSE` for more information.
