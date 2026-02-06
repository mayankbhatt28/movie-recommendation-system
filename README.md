from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# -------------------------------
# Movie Dataset
# -------------------------------
movies = {
    "3 Idiots": "college friendship comedy drama education",
    "PK": "comedy drama social satire religion",
    "Dangal": "sports wrestling family motivation",
    "Chak De India": "sports hockey patriotism motivation",
    "Lagaan": "sports cricket history village",
    "Taare Zameen Par": "education emotional child drama",
    "Sultan": "sports wrestling romance motivation",
    "Bahubali": "action epic war kingdom fantasy",
    "KGF": "action crime power gangster",
    "War": "action thriller spy intelligence",

    "Pathaan": "action spy thriller patriotism",
    "Tiger Zinda Hai": "action spy terrorism",
    "Drishyam": "crime thriller suspense family",
    "Andhadhun": "crime thriller mystery dark comedy",
    "Shershaah": "war army patriotism biography",
    "URI": "war army patriotism surgical strike",
    "Rang De Basanti": "patriotism youth drama",
    "Swades": "patriotism village development drama",

    "Inception": "science fiction thriller mind heist",
    "Interstellar": "science fiction space time emotion",
    "Avengers": "superhero action fantasy team",
    "Iron Man": "superhero technology action",
    "Batman Begins": "superhero crime action dark",
    "Joker": "psychological crime drama",
    "Titanic": "romance tragedy love",
    "Forrest Gump": "drama life inspiration",
    "Gladiator": "action war revenge history",
    "John Wick": "action revenge crime"
}

movie_names = list(movies.keys())
movie_descriptions = list(movies.values())

# -------------------------------
# Vectorization
# -------------------------------
vectorizer = TfidfVectorizer(stop_words='english')
tfidf_matrix = vectorizer.fit_transform(movie_descriptions)

# -------------------------------
# Similarity Calculation
# -------------------------------
similarity_matrix = cosine_similarity(tfidf_matrix)

# -------------------------------
# Recommendation Function
# -------------------------------
def recommend_movie(movie_name, top_n=5):
    movie_name = movie_name.strip()

    if movie_name not in movie_names:
        print("\n❌ Movie not found!")
        print("Available movies:\n")
        print(", ".join(movie_names))
        return

    index = movie_names.index(movie_name)
    similarity_scores = list(enumerate(similarity_matrix[index]))
    similarity_scores = sorted(similarity_scores, key=lambda x: x[1], reverse=True)

    print(f"\n🎥 Movies similar to '{movie_name}':\n")
    count = 0
    for i in similarity_scores:
        if movie_names[i[0]] != movie_name:
            print("➡️", movie_names[i[0]])
            count += 1
        if count == top_n:
            break

# -------------------------------
# Main Program
# -------------------------------
print("\n🎬 Movie Recommendation System")
print("-" * 40)
print("\nAvailable Movies:\n")
print(", ".join(movie_names))

user_input = input("\nEnter a movie name: ")
recommend_movie(user_input)

