# CORD-19 Data Analysis Notebook
# File: cord19_analysis.ipynb
# This notebook guides you through Parts 1-5 of the assignment.
# Cells are separated with "# %%" so you can run them in Jupyter (or VSCode).

# %%
"""
# CORD-19 Metadata: Data Loading, Cleaning, Analysis, and Streamlit App

This notebook follows the project outline:

Part 1: Data Loading and Basic Exploration
Part 2: Data Cleaning and Preparation
Part 3: Data Analysis and Visualization
Part 4: Streamlit Application
Part 5: Documentation and Reflection

**Instructions**: Place the `metadata.csv` file in the same folder as this notebook.
If you don't have required libraries installed, run the install cell below.
"""

# %%
# Optional: install required libraries (uncomment if needed)
# !pip install pandas matplotlib wordcloud streamlit

# %%
# Part 1: Data Loading and Basic Exploration
import pandas as pd
import matplotlib.pyplot as plt
from wordcloud import WordCloud
import numpy as np
import os

pd.set_option('display.max_colwidth', 200)

DATA_PATH = 'metadata.cvs/CORD-19-research-challenge-metadata.json'  # <-- put metadata.csv here

# Load the data
print('Loading', DATA_PATH)
df = pd.read_csv(DATA_PATH)

# Examine first rows
print('\n--- First 5 rows ---')
print(df.head())

# Basic info
print('\n--- Shape ---')
print(df.shape)

print('\n--- Data types ---')
print(df.dtypes)

print('\n--- Missing values (top 20) ---')
print(df.isnull().sum().sort_values(ascending=False).head(20))

print('\n--- Numeric summary (if any numeric cols) ---')
print(df.describe(include=[np.number]))

# %%
# Quick sanity checks
print('\nColumns list:')
print(list(df.columns))

# %%
# Part 2: Data Cleaning and Preparation
# Work on a copy
df_clean = df.copy()

# Convert publish_time to datetime (coerce errors)
if 'publish_time' in df_clean.columns:
    df_clean['publish_time'] = pd.to_datetime(df_clean['publish_time'], errors='coerce')
    # Extract year
    df_clean['year'] = df_clean['publish_time'].dt.year
else:
    print('publish_time column not found; skipping date conversion')

# Create abstract word count
if 'abstract' in df_clean.columns:
    df_clean['abstract'] = df_clean['abstract'].fillna('')
    df_clean['abstract_word_count'] = df_clean['abstract'].apply(lambda x: len(str(x).split()))
else:
    df_clean['abstract_word_count'] = 0

# Check columns with many missing values
missing = df_clean.isnull().sum().sort_values(ascending=False)
print('\nTop columns with missing values:')
print(missing.head(20))

# Decide on dropping rows missing essential fields (title or publish_time)
essential_cols = []
if 'title' in df_clean.columns:
    essential_cols.append('title')
if 'publish_time' in df_clean.columns:
    essential_cols.append('publish_time')

print('\nEssential columns being used for dropping NA:', essential_cols)

if essential_cols:
    df_clean = df_clean.dropna(subset=essential_cols)
    print('After dropping rows with missing essential columns, shape:', df_clean.shape)

# Basic cleaned preview
print('\n--- Cleaned data sample ---')
print(df_clean[['title','journal','publish_time','year']].head())

# %%
# Part 3: Data Analysis and Visualization
# 1) Count papers by publication year
if 'year' in df_clean.columns:
    year_counts = df_clean['year'].value_counts().sort_index()
    print('\nPapers by year:\n', year_counts)
else:
    year_counts = pd.Series()
    print('No year column available')

# 2) Top journals
if 'journal' in df_clean.columns:
    top_journals = df_clean['journal'].fillna('Unknown').value_counts().head(20)
    print('\nTop journals:\n', top_journals)
else:
    top_journals = pd.Series()
    print('No journal column available')

# 3) Most frequent words in titles (simple approach)
import re
from collections import Counter

if 'title' in df_clean.columns:
    titles = df_clean['title'].dropna().astype(str).str.lower()
    # Very simple tokenization
    tokens = titles.apply(lambda s: re.findall(r"\b[a-z]{2,}\b", s))
    flat = [tok for sub in tokens for tok in sub]
    stopwords = set(["the","and","for","with","from","that","this","are","was","study","covid","covid19","sarscov2","covid-19"]) 
    filtered = [t for t in flat if t not in stopwords]
    word_counts = Counter(filtered).most_common(30)
    print('\nTop words in titles (simple frequency):')
    print(word_counts[:30])
else:
    print('No title column found')

# %%
# Visualizations - use matplotlib (each chart is its own figure)
import matplotlib
matplotlib.rcParams['figure.figsize'] = (10,5)

# Publications over time
if not year_counts.empty:
    fig1, ax1 = plt.subplots()
    ax1.bar(year_counts.index.astype(int), year_counts.values)
    ax1.set_title('Publications by Year')
    ax1.set_xlabel('Year')
    ax1.set_ylabel('Number of papers')
    plt.tight_layout()
    display(fig1)
else:
    print('Skipping publications over time plot')

# Top publishing journals (bar chart)
if not top_journals.empty:
    fig2, ax2 = plt.subplots()
    top_journals_head = top_journals.head(15)
    ax2.barh(top_journals_head.index[::-1], top_journals_head.values[::-1])
    ax2.set_title('Top Journals (by paper count)')
    ax2.set_xlabel('Number of papers')
    plt.tight_layout()
    display(fig2)
else:
    print('Skipping top journals plot')

# Word cloud of titles
if 'title' in df_clean.columns and len(titles) > 0:
    wc_text = ' '.join(titles.tolist())
    wc = WordCloud(width=1200, height=600, background_color='white', collocations=False).generate(wc_text)
    fig3, ax3 = plt.subplots(figsize=(12,6))
    ax3.imshow(wc, interpolation='bilinear')
    ax3.axis('off')
    ax3.set_title('Word Cloud of Titles')
    plt.tight_layout()
    display(fig3)
else:
    print('Skipping word cloud')

# Distribution of paper counts by source (if 'source_x' or 'source' exists)
source_col = None
for candidate in ['source_x','source','paper_id']:
    if candidate in df_clean.columns:
        source_col = candidate
        break

if source_col is not None:
    source_counts = df_clean[source_col].value_counts().head(20)
    fig4, ax4 = plt.subplots()
    ax4.bar(source_counts.index.astype(str), source_counts.values)
    ax4.set_title(f'Top values in {source_col}')
    ax4.set_xticklabels(source_counts.index.astype(str), rotation=45, ha='right')
    plt.tight_layout()
    display(fig4)
else:
    print('No obvious source column to plot')

# %%
# Part 4: Streamlit Application - create app.py file
streamlit_app = '''
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from wordcloud import WordCloud
import numpy as np

st.set_option('deprecation.showPyplotGlobalUse', False)
st.title('CORD-19 Data Explorer')
st.write('Simple exploration of COVID-19 research papers (metadata.csv required in the same folder)')

@st.cache_data
def load_data(path='metadata.csv'):
    df = pd.read_csv(path)
    if 'publish_time' in df.columns:
        df['publish_time'] = pd.to_datetime(df['publish_time'], errors='coerce')
        df['year'] = df['publish_time'].dt.year
    else:
        df['year'] = np.nan
    df['abstract'] = df.get('abstract','').fillna('')
    return df

df = load_data()

min_year = int(df['year'].min()) if df['year'].notna().any() else 2018
max_year = int(df['year'].max()) if df['year'].notna().any() else 2022

year_range = st.slider('Select year range', min_year, max_year, (min_year, max_year))
filtered = df[(df['year'] >= year_range[0]) & (df['year'] <= year_range[1])]

st.write('### Sample data', filtered[['title','journal','publish_time']].head(10))

# Publications over time
if 'year' in filtered.columns:
    year_counts = filtered['year'].value_counts().sort_index()
    fig, ax = plt.subplots()
    ax.bar(year_counts.index.astype(int), year_counts.values)
    ax.set_title('Publications per Year')
    st.pyplot(fig)

# Top journals
if 'journal' in filtered.columns:
    top_j = filtered['journal'].fillna('Unknown').value_counts().head(15)
    st.write('### Top journals')
    st.bar_chart(top_j)

# Word cloud
if filtered['title'].notna().any():
    titles = ' '.join(filtered['title'].dropna().astype(str).tolist())
    wc = WordCloud(width=800, height=400, background_color='white', collocations=False).generate(titles)
    st.image(wc.to_array(), use_column_width=True)

st.write('### Basic statistics')
st.write(filtered.describe(include='all'))

'''

with open('app.py', 'w', encoding='utf-8') as f:
    f.write(streamlit_app)

print('\nStreamlit app written to app.py. Run with: streamlit run app.py')

# %%
# Part 5: Documentation and Reflection
"""
Reflection notes (short):

- I loaded the CORD-19 metadata, inspected its shape and types, and handled missing publish_time and title by dropping rows missing these essentials.
- Converted publish_time to datetime and extracted year for time-based analysis.
- Created an abstract word count for basic text-based features.
- Visualized publications over time, top journals, and a word cloud of titles.
- Created a small Streamlit app (app.py) that provides interactive filtering by year and shows charts.

Challenges & tips:
- metadata.csv can be large. If your machine is memory constrained, load subsets (use nrows or use chunked reading).
- Many columns may have high missingness (authors, journal). Decide which columns are important for your analysis and drop/fill accordingly.

"""

print('\nNotebook run finished. Check app.py and the plots above.')
