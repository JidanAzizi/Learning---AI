import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score

# Mengambil data.
url = "https://raw.githubusercontent.com/JidanAzizi/LearningAI/refs/heads/main/personality_dataset.csv"
df = pd.read_csv(url)

# Pisahkan fitur dan target.
X = df.drop('Personality', axis=1)
y = df['Personality']

# Deteksi kolom numerik dan non-numerik.
non_numerik = X.select_dtypes(include='object').columns
if len(non_numerik) > 0:
    print("Kolom non-numerik ada pada bagian : ")
    for kolom in non_numerik:
        print(f"- {kolom}")
else:
    print("Semua kolom sudah numerik.")

# Encode kolom non-numerik menjadi numerik.
X = pd.get_dummies(X)

# Pembagian data menjadi data test dan data train.
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.1, random_state = 1
)

# Train menggunakan decision tree.
model = DecisionTreeClassifier(random_state=2)
model.fit(X_train, y_train)

# Prediksi data test.
y_pred = model.predict(X_test)

print("Evaluasi Model:")
print("Akurasi: {:.1f}%".format(accuracy_score(y_test, y_pred) * 100))


# Buat data baru untuk prediksi.
dataBaru = pd.DataFrame([{
    'Time_spent_Alone': 4.0,
    'Stage_fear': 'No',
    'Social_event_attendance': 3.5,
    'Going_outside': 4.2,
    'Drained_after_socializing': 'No',
    'Friends_circle_size': 5.0,
    'Post_frequency': 2.0
}])

data_baru_encoded = pd.get_dummies(dataBaru)
data_baru_encoded = data_baru_encoded.reindex(columns=X.columns, fill_value=0)

hasil_prediksi = model.predict(data_baru_encoded)
print("Prediksi Kepribadian untuk Data Baru:", hasil_prediksi[0])