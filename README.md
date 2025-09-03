## Step 1: Load the Dataset

```python
import pandas as pd

# Replace with your dataset path
df = pd.read_csv("spam.csv")

# Show basic info
print(df.shape)
print(df.head())
```
## Step 2: Understand the Dataset Structure

```python
# Column names and data types
df.info()

print("*" * 50)

# Summary of null values
print(df.isnull().sum())

# Check for duplicates
print("Duplicate rows:", df.duplicated().sum())
```

## Step 3: Analyze the Target Column (Category)

```python
print(df['Category'].value_counts())

# Map text labels to numeric (0 = ham, 1 = spam)
df['Category'] = df['Category'].map({'ham': 0, 'spam': 1})

print(df['Category'].value_counts())
```

## Step 4: Clean and Preprocess the Text Data

```python
import nltk
import string
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

# Download required NLTK resources
nltk.download('stopwords')
nltk.download('wordnet')
nltk.download('omw-1.4')

stop_words = set(stopwords.words('english'))
lemmatizer = WordNetLemmatizer()

def clean_message(text):
    # Lowercase
    text = text.lower()
    # Remove punctuation
    text = text.translate(str.maketrans('', '', string.punctuation))
    # Tokenize and remove stopwords + lemmatize
    tokens = text.split()
    cleaned = [lemmatizer.lemmatize(word) for word in tokens if word not in stop_words]
    return ' '.join(cleaned)

# Apply cleaning
df['cleaned_message'] = df['Message'].apply(clean_message)

# Preview cleaned messages
print(df[['Message', 'cleaned_message']].head())

```

## Step 5: Visualize the Data (EDA)

```python
import seaborn as sns
import matplotlib.pyplot as plt
from wordcloud import WordCloud

print(df['Category'].value_counts())

# Bar plot
sns.countplot(x='Category', data=df)
plt.title("Distribution of Ham vs Spam Messages")
plt.xticks([0, 1], ['ham', 'spam'])
plt.show()

# Word clouds
legit_text = ' '.join(df[df['Category'] == 0]['cleaned_message'])
spam_text = ' '.join(df[df['Category'] == 1]['cleaned_message'])

# Ham messages
wordcloud_legit = WordCloud(width=600, height=400).generate(legit_text)
plt.imshow(wordcloud_legit, interpolation='bilinear')
plt.axis('off')
plt.title("Normal Messages Word Cloud")
plt.show()

# Spam messages
wordcloud_spam = WordCloud(width=600, height=400, colormap='Reds').generate(spam_text)
plt.imshow(wordcloud_spam, interpolation='bilinear')
plt.axis('off')
plt.title("Spam Messages Word Cloud")
plt.show()
```
## Step 6: Feature Extraction (TF-IDF)

```python
from sklearn.feature_extraction.text import TfidfVectorizer

# Initialize vectorizer
vectorizer = TfidfVectorizer(max_features=5000)

# Transform cleaned text into features
X = vectorizer.fit_transform(df['cleaned_message'])

# Labels
y = df['Category']

# 1. Shape of the TF-IDF matrix
print("TF-IDF Matrix shape:", X.shape)

# 2. Get the TF-IDF feature names (words)
feature_names = vectorizer.get_feature_names_out()
print("Number of features (words):", len(feature_names))

# 3. Convert first 5 vectorized rows to a readable DataFrame
sample_vector = X[:5].toarray()
sample_df = pd.DataFrame(sample_vector, columns=feature_names)

# Show top features per message
print(sample_df.T[sample_df.T > 0].dropna(how='all').head(15))
```

## Step 7: Save Processed Data

```python
df.to_csv("processed_spam_data.csv", index=False)
print("Processed dataset saved as 'processed_spam_data.csv'")
```
