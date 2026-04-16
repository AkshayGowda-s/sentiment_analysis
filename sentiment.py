# ============================================================
# SENTIMENT ANALYSIS OF IMDB MOVIE REVIEWS
# VTU 6th Semester - NLP Mini Project (21CS62)
# ============================================================

import pandas as pd
import re
import nltk
from nltk.corpus import stopwords
from textblob import TextBlob
import matplotlib.pyplot as plt
from wordcloud import WordCloud
from sklearn.metrics import accuracy_score, classification_report

# ============================================================
# STEP 1: Download NLTK Data (only runs once)
# ============================================================
nltk.download('stopwords')
nltk.download('punkt')
stop_words = set(stopwords.words('english'))
print("✅ Step 1 Done: NLTK data loaded")

# ============================================================
# STEP 2: Load Dataset
# ============================================================
df = pd.read_csv('dataset.csv')
print(f"✅ Step 2 Done: Dataset loaded — {len(df)} reviews found")
print(f"   Columns: {list(df.columns)}")
print(f"   Sample:\n{df.head(3)}\n")

# ============================================================
# STEP 3: Text Preprocessing
# ============================================================
def clean_text(text):
    text = text.lower()                          # lowercase
    text = re.sub(r'<.*?>', '', text)            # remove HTML tags
    text = re.sub(r'[^a-z\s]', '', text)         # remove punctuation/numbers
    words = text.split()
    words = [w for w in words if w not in stop_words]  # remove stopwords
    return ' '.join(words)

df['cleaned'] = df['review'].apply(clean_text)
print("✅ Step 3 Done: Text preprocessing complete")
print(f"   Original : {df['review'][0][:80]}...")
print(f"   Cleaned  : {df['cleaned'][0][:80]}...\n")

# ============================================================
# STEP 4: Sentiment Classification using TextBlob
# ============================================================
def get_sentiment(text):
    score = TextBlob(text).sentiment.polarity
    if score > 0:
        return 'positive'
    elif score < 0:
        return 'negative'
    else:
        return 'neutral'

# Run on first 5000 reviews (faster for testing)
df_test = df.head(5000).copy()
df_test['predicted'] = df_test['cleaned'].apply(get_sentiment)
print("✅ Step 4 Done: Sentiment classification complete")
print(f"   Distribution:\n{df_test['predicted'].value_counts()}\n")

# ============================================================
# STEP 5: Accuracy Evaluation
# ============================================================
# The dataset only has 'positive' and 'negative' labels
# so we filter out 'neutral' predictions for fair comparison
df_eval = df_test[df_test['predicted'] != 'neutral'].copy()
acc = accuracy_score(df_eval['sentiment'], df_eval['predicted'])
print("✅ Step 5 Done: Accuracy Evaluation")
print(f"   Accuracy : {acc * 100:.2f}%")
print(f"\n   Detailed Report:\n")
print(classification_report(df_eval['sentiment'], df_eval['predicted']))

# ============================================================
# STEP 6: Visualization 1 — Sentiment Bar Chart
# ============================================================
counts = df_test['predicted'].value_counts()
colors = {'positive': 'green', 'negative': 'red', 'neutral': 'gray'}
bar_colors = [colors[label] for label in counts.index]

plt.figure(figsize=(7, 5))
plt.bar(counts.index, counts.values, color=bar_colors, edgecolor='black')
plt.title('Sentiment Distribution of IMDb Reviews', fontsize=14)
plt.xlabel('Sentiment')
plt.ylabel('Number of Reviews')
plt.tight_layout()
plt.savefig('sentiment_chart.png')
plt.show()
print("✅ Step 6 Done: Bar chart saved as sentiment_chart.png")

# ============================================================
# STEP 7: Visualization 2 — Word Clouds
# ============================================================
positive_text = ' '.join(df_test[df_test['predicted'] == 'positive']['cleaned'])
negative_text = ' '.join(df_test[df_test['predicted'] == 'negative']['cleaned'])

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

wc_pos = WordCloud(width=600, height=400, background_color='white',
                   colormap='Greens').generate(positive_text)
axes[0].imshow(wc_pos, interpolation='bilinear')
axes[0].axis('off')
axes[0].set_title('Positive Reviews - Word Cloud', fontsize=13)

wc_neg = WordCloud(width=600, height=400, background_color='white',
                   colormap='Reds').generate(negative_text)
axes[1].imshow(wc_neg, interpolation='bilinear')
axes[1].axis('off')
axes[1].set_title('Negative Reviews - Word Cloud', fontsize=13)

plt.tight_layout()
plt.savefig('wordcloud.png')
plt.show()
print("✅ Step 7 Done: Word clouds saved as wordcloud.png")

# ============================================================
# STEP 8: Test on Custom Reviews (your own input)
# ============================================================
print("\n✅ Step 8: Testing on custom reviews")
my_reviews = [
    "This movie was absolutely fantastic and thrilling!",
    "Terrible plot, boring characters, complete waste of time.",
    "It was okay, nothing special really.",
    "Brilliant acting and a gripping story from start to finish.",
    "I fell asleep halfway through, very disappointing."
]

print(f"\n{'Review':<55} {'Polarity':>10} {'Sentiment':>12}")
print("-" * 80)
for review in my_reviews:
    cleaned = clean_text(review)
    score = TextBlob(cleaned).sentiment.polarity
    sentiment = get_sentiment(cleaned)
    print(f"{review[:53]:<55} {score:>10.3f} {sentiment:>12}")

print("\n🎉 Project Complete! Check your folder for sentiment_chart.png and wordcloud.png")