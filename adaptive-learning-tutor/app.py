import streamlit as st
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score


# Dataset
class StudentDataset:
    def __init__(self, n_students=200, n_exercises=50):
        self.n_students = n_students
        self.n_exercises = n_exercises
        self.topics = ['Algebra', 'Geometry', 'Statistics', 'Calculus']

    def generate(self):
        np.random.seed(42)

        # Exercise catalog (GLOBAL)
        exercise_catalog = []
        for ex_id in range(self.n_exercises):
            exercise_catalog.append([
                ex_id,
                np.random.choice(self.topics),
                np.random.randint(1, 6)
            ])

        exercise_df = pd.DataFrame(
            exercise_catalog,
            columns=['ExerciseID', 'Topic', 'Difficulty']
        )

        # Student attempts
        students = []
        for student_id in range(self.n_students):
            hours = np.random.randint(0, 10)
            prior = np.random.randint(0, 2)

            for _, ex in exercise_df.iterrows():
                prob = 0.2 * hours - 0.3 * ex['Difficulty'] + 0.5 * prior
                prob = 1 / (1 + np.exp(-prob))
                outcome = np.random.binomial(1, prob)

                students.append([
                    student_id,
                    hours,
                    prior,
                    ex['ExerciseID'],
                    ex['Difficulty'],
                    ex['Topic'],
                    outcome
                ])

        return pd.DataFrame(
            students,
            columns=[
                'StudentID', 'Hours', 'Prior',
                'ExerciseID', 'Difficulty', 'Topic', 'Pass'
            ]
        )


# Model
class StudentModel:
    def __init__(self):
        self.model = RandomForestClassifier(n_estimators=50, random_state=42)

    def train(self, X_train, y_train):
        self.model.fit(X_train, y_train)

    def predict_proba(self, X):
        return self.model.predict_proba(X)[:,1]


# Recommender
class ExerciseRecommender:
    def __init__(self, model, exercises_df):
        self.model = model
        self.exercises_df = exercises_df

    def recommend(self, hours, prior, topics_selected):
        # Build a UNIQUE exercise catalog (50 exercises, not per-student rows)
        exercises = (
            self.exercises_df[['ExerciseID', 'Topic', 'Difficulty']]
            .drop_duplicates()
            .reset_index(drop=True)
        )

        # Topic filtering
        if topics_selected:
            exercises = exercises[exercises['Topic'].isin(topics_selected)]

        # Add user features
        exercises['Hours'] = hours
        exercises['Prior'] = prior

        # Predict probability of passing each exercise
        features = exercises[['Hours', 'Prior', 'Difficulty']]
        exercises['ProbPass'] = self.model.predict_proba(features)

        # Sort exercises (weakest first = best recommendations)
        exercises = exercises.sort_values('ProbPass')

        # Return ALL exercises (no hard limit)
        return exercises[['ExerciseID', 'Topic', 'Difficulty', 'ProbPass']]


# Streamlit
st.title("Intelligent Adaptive Learning System")
st.write("Predict weaknesses and recommend personalised exercises.")

# Generate dataset
dataset = StudentDataset()
data = dataset.generate()

# Train model
X = data[['Hours','Prior','Difficulty']]
y = data['Pass']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
model = StudentModel()
model.train(X_train, y_train)
accuracy = accuracy_score(y_test, model.model.predict(X_test))
st.write(f"Model Accuracy: {accuracy:.2f}")

# User input
st.subheader("Your Inputs")
hours = st.slider("Hours Studied", 0, 10, 5)
prior = st.radio("Prior Knowledge", (0,1), index=0)
topics_selected = st.multiselect("Select Topics of Interest", dataset.topics, default=dataset.topics)

# Recommend exercises
recommender = ExerciseRecommender(model, data)
recommended = recommender.recommend(hours, prior, topics_selected)

# Map numeric difficulty to Easy/Medium/Hard
def difficulty_label(d):
    if d <= 2:
        return "Easy"
    elif d == 3:
        return "Medium"
    else:
        return "Hard"

recommended = recommended.copy()
recommended['Difficulty'] = recommended['Difficulty'].apply(difficulty_label)
recommended['ProbPass'] = (recommended['ProbPass']*100).round(1).astype(str) + " %"
recommended.reset_index(drop=True, inplace=True)
recommended.index += 1  # Make Exercise Number start from 1
recommended.index.name = "Exercise"

st.subheader("Recommended Exercises")
st.dataframe(recommended, width='content')
